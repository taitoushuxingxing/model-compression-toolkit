"""
结构化剪枝（Structured Pruning）示例
基于 L1 范数的通道剪枝，实际移除通道，真正减小模型大小

运行方式：
    python pruning/structured_pruning.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table,
    train_one_epoch
)


class PrunableCNN(nn.Module):
    """
    可剪枝的 CNN 模型
    使用 BatchNorm 的缩放因子（gamma）来评估通道重要性
    Network Slimming 方法的简化版本
    """

    def __init__(self, channels=None, num_classes=10):
        """
        参数：
            channels: 每个卷积层的通道数列表 [c1, c2, c3]
                      默认为 [32, 64, 128]
            num_classes: 分类数
        """
        super(PrunableCNN, self).__init__()

        if channels is None:
            channels = [32, 64, 128]  # 默认通道数

        c1, c2, c3 = channels

        # 卷积块 1：3 → c1
        self.conv1 = nn.Conv2d(3, c1, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c1)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 卷积块 2：c1 → c2
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c2)
        self.pool2 = nn.MaxPool2d(2, 2)

        # 卷积块 3：c2 → c3
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(c3)
        self.pool3 = nn.MaxPool2d(2, 2)

        # 全连接层
        self.fc1 = nn.Linear(c3 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.5)

        # 记录当前通道数（方便剪枝后查看）
        self.channels = channels

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


def get_channel_importance(conv_layer, bn_layer=None):
    """
    评估卷积层每个输出通道的重要性

    评估方法（二选一）：
    1. 如果有 BN 层：使用 BN 层的 gamma（缩放因子）绝对值
       - gamma 越小，对应通道被 BN 压制得越厉害，越不重要
       - 这是 Network Slimming 论文的方法
    2. 如果没有 BN 层：使用卷积核的 L1 范数
       - ||W_c||_1 越小，该通道对输出的贡献越小

    参数：
        conv_layer: 卷积层
        bn_layer: 对应的 BN 层（可选）

    返回：
        importance: 每个通道的重要性分数（shape: [out_channels]）
    """
    if bn_layer is not None:
        # 使用 BN gamma 值作为通道重要性指标
        importance = bn_layer.weight.data.abs().clone()
    else:
        # 使用卷积核的 L1 范数
        # 对每个输出通道，计算所有 in_channels × kH × kW 个权重的 L1 范数
        importance = conv_layer.weight.data.abs().sum(dim=[1, 2, 3])

    return importance


def compute_pruning_mask(importance, prune_ratio):
    """
    根据重要性分数计算剪枝掩码

    参数：
        importance: 通道重要性分数
        prune_ratio: 剪枝比例（0.0 ~ 1.0）

    返回：
        keep_indices: 保留的通道索引
        prune_indices: 被剪除的通道索引
    """
    num_channels = importance.size(0)
    num_keep = max(1, int(num_channels * (1 - prune_ratio)))  # 至少保留 1 个通道

    # 按重要性排序，保留重要性最高的 num_keep 个通道
    sorted_indices = importance.argsort(descending=True)
    keep_indices = sorted_indices[:num_keep].sort()[0]  # 排序以保持原始顺序
    prune_indices = sorted_indices[num_keep:]

    return keep_indices, prune_indices


def prune_conv_layer(conv_layer, bn_layer, keep_indices, next_conv_layer=None):
    """
    实际移除卷积层的通道（不是 mask，而是真正缩小权重矩阵）

    当剪枝一个卷积层的输出通道时：
    1. 当前卷积层：删除对应的输出通道（weight[out_c, :, :, :]）
    2. 当前 BN 层：删除对应的 BN 参数（weight[out_c], bias[out_c], mean, var）
    3. 下一个卷积层：删除对应的输入通道（weight[:, in_c, :, :]）

    参数：
        conv_layer: 要剪枝的卷积层
        bn_layer: 对应的 BN 层
        keep_indices: 保留的通道索引
        next_conv_layer: 下一个卷积层（需要同步修改输入通道）

    返回：
        new_conv: 剪枝后的新卷积层
        new_bn: 剪枝后的新 BN 层
    """
    # 获取当前层参数
    old_out_channels = conv_layer.out_channels
    new_out_channels = len(keep_indices)
    in_channels = conv_layer.in_channels
    kernel_size = conv_layer.kernel_size
    padding = conv_layer.padding
    bias = conv_layer.bias is not None

    # 创建新的（更小的）卷积层
    new_conv = nn.Conv2d(
        in_channels, new_out_channels,
        kernel_size=kernel_size, padding=padding, bias=bias
    )

    # 复制保留通道的权重
    new_conv.weight.data = conv_layer.weight.data[keep_indices, :, :, :].clone()
    if bias:
        new_conv.bias.data = conv_layer.bias.data[keep_indices].clone()

    # 创建新的（更小的）BN 层
    new_bn = nn.BatchNorm2d(new_out_channels)
    new_bn.weight.data = bn_layer.weight.data[keep_indices].clone()
    new_bn.bias.data = bn_layer.bias.data[keep_indices].clone()
    new_bn.running_mean.data = bn_layer.running_mean.data[keep_indices].clone()
    new_bn.running_var.data = bn_layer.running_var.data[keep_indices].clone()

    # 修改下一个卷积层的输入通道
    if next_conv_layer is not None:
        old_weight = next_conv_layer.weight.data
        next_conv_layer.weight.data = old_weight[:, keep_indices, :, :].clone()

    print(f"  通道剪枝：{old_out_channels} → {new_out_channels} "
          f"（保留 {new_out_channels/old_out_channels*100:.1f}%）")

    return new_conv, new_bn


def prune_model_channels(model, prune_ratio=0.5):
    """
    对整个模型进行通道剪枝

    剪枝策略：对每个卷积块，根据 BN gamma 值移除不重要的通道

    参数：
        model: PrunableCNN 模型
        prune_ratio: 剪枝比例（每层保留 1-prune_ratio 的通道）

    返回：
        new_model: 剪枝后的新模型
    """
    print(f"\n通道剪枝（剪枝比例: {prune_ratio*100:.0f}%）...")

    # 计算各卷积层的新通道数
    conv_blocks = [
        (model.conv1, model.bn1, model.conv2),   # conv1 的输出通道 = conv2 的输入通道
        (model.conv2, model.bn2, model.conv3),   # conv2 的输出通道 = conv3 的输入通道
        (model.conv3, model.bn3, None),           # conv3 的输出通道 = fc1 的输入
    ]

    # 存储每层保留的通道数
    new_channels = []
    keep_indices_list = []

    for conv, bn, next_conv in conv_blocks:
        # 计算通道重要性
        importance = get_channel_importance(conv, bn)
        # 确定保留的通道
        keep_indices, prune_indices = compute_pruning_mask(importance, prune_ratio)
        new_channels.append(len(keep_indices))
        keep_indices_list.append(keep_indices)

    print(f"  原始通道数: {model.channels}")
    print(f"  剪枝后通道数: {new_channels}")

    # 创建新的模型（具有更小的通道数）
    new_model = PrunableCNN(channels=new_channels, num_classes=10)

    # 逐层复制权重
    # --- 卷积块 1 ---
    keep1 = keep_indices_list[0]
    new_model.conv1.weight.data = model.conv1.weight.data[keep1, :, :, :].clone()
    new_model.bn1.weight.data = model.bn1.weight.data[keep1].clone()
    new_model.bn1.bias.data = model.bn1.bias.data[keep1].clone()
    new_model.bn1.running_mean.data = model.bn1.running_mean.data[keep1].clone()
    new_model.bn1.running_var.data = model.bn1.running_var.data[keep1].clone()

    # --- 卷积块 2 ---
    keep2 = keep_indices_list[1]
    new_model.conv2.weight.data = model.conv2.weight.data[keep2, :, :, :][:, keep1, :, :].clone()
    new_model.bn2.weight.data = model.bn2.weight.data[keep2].clone()
    new_model.bn2.bias.data = model.bn2.bias.data[keep2].clone()
    new_model.bn2.running_mean.data = model.bn2.running_mean.data[keep2].clone()
    new_model.bn2.running_var.data = model.bn2.running_var.data[keep2].clone()

    # --- 卷积块 3 ---
    keep3 = keep_indices_list[2]
    new_model.conv3.weight.data = model.conv3.weight.data[keep3, :, :, :][:, keep2, :, :].clone()
    new_model.bn3.weight.data = model.bn3.weight.data[keep3].clone()
    new_model.bn3.bias.data = model.bn3.bias.data[keep3].clone()
    new_model.bn3.running_mean.data = model.bn3.running_mean.data[keep3].clone()
    new_model.bn3.running_var.data = model.bn3.running_var.data[keep3].clone()

    # --- 全连接层 1 ---
    # fc1 的输入维度变为 new_c3 * 4 * 4
    c3_new = len(keep3)
    c3_orig = len(keep_indices_list[2]) if len(keep_indices_list[2]) < model.channels[2] else model.channels[2]

    # 重构 fc1 的权重：只保留对应 keep3 通道的输入特征
    fc1_weight = model.fc1.weight.data  # [256, c3_orig * 16]
    fc1_weight_reshaped = fc1_weight.view(256, model.channels[2], 4, 4)  # [256, c3, 4, 4]
    new_fc1_weight = fc1_weight_reshaped[:, keep3, :, :].contiguous().view(256, -1)

    new_model.fc1.weight.data = new_fc1_weight.clone()
    new_model.fc1.bias.data = model.fc1.bias.data.clone()

    # --- 全连接层 2（输出层，不变）---
    new_model.fc2.weight.data = model.fc2.weight.data.clone()
    new_model.fc2.bias.data = model.fc2.bias.data.clone()

    return new_model


def finetune_pruned_model(model, train_loader, test_loader, device, num_epochs=3):
    """
    对剪枝后的模型进行微调，恢复精度

    参数：
        model: 剪枝后的模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        device: 运行设备
        num_epochs: 微调轮数

    返回：
        model: 微调后的模型
        best_acc: 最优精度
    """
    print(f"\n微调剪枝后的模型（{num_epochs} 个 epoch）...")

    # 使用较小的学习率微调
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    model = model.to(device)
    best_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_acc, _ = evaluate_model(model, test_loader, device)

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(model.state_dict())

        print(f"  微调 Epoch [{epoch+1}/{num_epochs}] "
              f"训练精度: {train_acc:.2f}% 测试精度: {test_acc:.2f}%")

    if best_state:
        model.load_state_dict(best_state)

    return model, best_acc


def main():
    """主函数：演示结构化通道剪枝完整流程"""
    print("="*60)
    print("结构化通道剪枝示例")
    print("="*60)

    device = get_device()

    # --------------------------------------------------------
    # 加载数据
    # --------------------------------------------------------
    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=5000,
        test_subset=1000
    )

    # --------------------------------------------------------
    # 第一步：训练基准模型
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第一步：训练基准 PrunableCNN 模型")
    print("="*60)

    base_model = PrunableCNN(channels=[32, 64, 128], num_classes=10)
    base_model, base_acc = train_model(
        base_model, train_loader, test_loader,
        num_epochs=5, lr=0.01, device=device
    )
    base_size = get_model_size_mb(base_model)
    base_time = measure_inference_time(base_model.to('cpu'), device='cpu')
    print(f"\n基准模型：精度 {base_acc:.2f}%，大小 {base_size:.2f} MB，推理时间 {base_time:.1f} ms")
    print(f"通道数配置: {base_model.channels}")

    # --------------------------------------------------------
    # 第二步：不同剪枝比例的通道剪枝
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第二步：不同剪枝比例的结构化通道剪枝对比")
    print("="*60)

    prune_ratios = [0.25, 0.5, 0.75]
    results = []
    results.append([
        "基准（未剪枝）", str(base_model.channels),
        f"{base_acc:.2f}%", "基准",
        f"{base_size:.2f} MB", "1×",
        f"{base_time:.1f} ms", "1×"
    ])

    for prune_ratio in prune_ratios:
        print(f"\n{'='*40}")
        print(f"剪枝比例: {prune_ratio*100:.0f}%")
        print(f"{'='*40}")

        # 通道剪枝
        pruned_model = prune_model_channels(base_model, prune_ratio)

        # 剪枝直接评估（剪枝后还未微调）
        pruned_acc_before, _ = evaluate_model(pruned_model, test_loader, device)
        pruned_size = get_model_size_mb(pruned_model)
        pruned_time = measure_inference_time(pruned_model.to('cpu'), device='cpu')

        print(f"  剪枝后（未微调）：精度 {pruned_acc_before:.2f}%，"
              f"大小 {pruned_size:.2f} MB，时间 {pruned_time:.1f} ms")

        # 微调
        pruned_model, pruned_acc = finetune_pruned_model(
            pruned_model, train_loader, test_loader, device, num_epochs=3
        )
        pruned_size = get_model_size_mb(pruned_model.to('cpu'))
        pruned_time = measure_inference_time(pruned_model.to('cpu'), device='cpu')

        print(f"  剪枝后（微调后）：精度 {pruned_acc:.2f}%，"
              f"大小 {pruned_size:.2f} MB，时间 {pruned_time:.1f} ms")

        results.append([
            f"通道剪枝 {prune_ratio*100:.0f}%",
            str(pruned_model.channels),
            f"{pruned_acc:.2f}%",
            f"{pruned_acc - base_acc:+.2f}%",
            f"{pruned_size:.2f} MB",
            f"{base_size/max(pruned_size, 0.01):.1f}×",
            f"{pruned_time:.1f} ms",
            f"{base_time/max(pruned_time, 0.001):.1f}×"
        ])

    # 打印汇总表格
    print("\n" + "="*60)
    print("结构化通道剪枝对比结果：")
    headers = ["方法", "通道配置", "精度", "精度变化", "模型大小", "压缩比", "推理时间", "加速比"]
    print_comparison_table(results, headers)

    print("\n说明：")
    print("  结构化剪枝直接移除通道，模型大小立即减小，无需特殊硬件支持")
    print("  微调可以显著恢复剪枝带来的精度损失")
    print("  通道剪枝比例越大，模型越小，但精度损失也越大")


if __name__ == '__main__':
    main()
