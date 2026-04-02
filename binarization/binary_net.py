"""
二值化网络定义与训练
对比全精度网络 vs 二值化网络的性能

运行方式：
    python binarization/binary_net.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.models import SimpleCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table,
    count_parameters, train_one_epoch
)
from binarization.binary_layers import BinaryConv2d, BinaryLinear, count_binary_model_bits


class BinaryNet(nn.Module):
    """
    二值化卷积神经网络（仅权重二值化，BinaryConnect 风格）

    架构与 SimpleCNN 相同，但卷积层和全连接层（除分类头外）使用二值化层。
    关键设计决策：
    1. 第一层（输入层）保留全精度：输入图像的动态范围大，二值化损失严重
    2. 最后一层（分类头）保留全精度：输出层需要精确的 logits
    3. 中间层使用 BinaryConv2d/BinaryLinear
    4. 每个二值化层后使用 BatchNorm（防止训练不稳定）
    """

    def __init__(self, num_classes=10, use_scaling=True, binary_activation=False):
        """
        参数：
            num_classes: 分类数
            use_scaling: 是否使用 XNOR-Net 风格的缩放因子
            binary_activation: 是否同时二值化激活值（True → BNN，False → BinaryConnect）
        """
        super(BinaryNet, self).__init__()

        self.use_scaling = use_scaling
        self.binary_activation = binary_activation

        # ===== 第一层：全精度（输入层）=====
        # 不二值化第一层，因为 RGB 图像的动态范围与二值化不兼容
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # ===== 中间层：二值化卷积 =====
        self.conv2 = BinaryConv2d(
            32, 64, kernel_size=3, padding=1, bias=False,
            use_scaling=use_scaling, binary_activation=binary_activation
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = BinaryConv2d(
            64, 128, kernel_size=3, padding=1, bias=False,
            use_scaling=use_scaling, binary_activation=binary_activation
        )
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # ===== 二值化全连接层 =====
        self.fc1 = BinaryLinear(
            128 * 4 * 4, 256, bias=True,
            use_scaling=use_scaling
        )
        self.bn_fc1 = nn.BatchNorm1d(256)

        # ===== 最后一层：全精度（分类头）=====
        # 不二值化最后一层，保留精确的 logits 值
        self.fc2 = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        # 第一层：全精度卷积
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))

        # 中间层：二值化卷积
        # 注意：如果 binary_activation=True，BinaryConv2d 会在卷积前二值化输入
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        # 展平
        x = x.view(x.size(0), -1)

        # 二值化全连接层
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)

        # 最后一层：全精度输出
        x = self.fc2(x)
        return x


def train_binary_network(
    model, train_loader, test_loader,
    num_epochs=15, lr=0.001, device='cpu'
):
    """
    训练二值化网络

    二值化网络的训练策略：
    1. 使用较小的初始学习率（二值化网络更敏感）
    2. 使用 Adam 优化器（比 SGD 更稳定）
    3. 在训练过程中，权重在 [-1, 1] 范围内保持连续，只在前向传播时二值化
    4. 可以使用权重裁剪（clip）将影子权重保持在 [-1, 1] 内

    参数：
        model: 二值化网络
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        num_epochs: 训练轮数
        lr: 初始学习率
        device: 运行设备

    返回：
        model: 训练好的模型
        best_acc: 最优精度
    """
    print(f"\n训练二值化网络（Adam 优化器，lr={lr}，{num_epochs} epochs）")

    model = model.to(device)

    # 使用 Adam 优化器（对二值化网络更友好）
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    # 使用 ReduceLROnPlateau：当精度不提升时降低学习率
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3, verbose=True
    )

    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()

            # 可选：梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            # 可选：将影子权重裁剪到 [-1, 1] 范围
            # 这确保 STE 的假设（|W| <= 1 时梯度不截断）是合理的
            with torch.no_grad():
                for module in model.modules():
                    if isinstance(module, (BinaryConv2d, BinaryLinear)):
                        module.weight.data.clamp_(-1.0, 1.0)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = 100.0 * correct / total
        avg_loss = total_loss / total

        # 测试集评估
        model.eval()
        test_acc, _ = evaluate_model(model, test_loader, device)
        scheduler.step(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % 3 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:3d}/{num_epochs}] "
                  f"损失: {avg_loss:.4f} 训练精度: {train_acc:.2f}% "
                  f"测试精度: {test_acc:.2f}% "
                  f"lr: {optimizer.param_groups[0]['lr']:.6f}")

    if best_state:
        model.load_state_dict(best_state)

    return model, best_acc


def estimate_binary_model_size(model):
    """
    估算二值化模型的理论存储大小

    注意：PyTorch 无法直接存储 1-bit 权重，
    这里计算的是理论上（如用专用二值存储格式）的大小

    参数：
        model: 含二值化层的模型

    返回：
        theoretical_size_mb: 理论二值化存储大小（MB）
        actual_size_mb: 实际 PyTorch 存储大小（MB）
    """
    binary_bits, fp32_bits, _ = count_binary_model_bits(model)

    # 理论大小：二值化层用 1 bit，全精度层用 32 bits
    total_bits = binary_bits + fp32_bits
    theoretical_size_mb = total_bits / (8 * 1024 * 1024)

    # 实际 PyTorch 存储大小（仍然是 FP32）
    actual_size_mb = get_model_size_mb(model)

    return theoretical_size_mb, actual_size_mb


def main():
    """主函数：对比全精度网络 vs 不同二值化配置的网络"""
    print("="*60)
    print("二值化网络（Binarization）示例")
    print("="*60)
    print("注意：STE 允许梯度通过 Sign 函数，使二值化网络可以训练")

    device = get_device()

    # --------------------------------------------------------
    # 加载数据
    # --------------------------------------------------------
    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=10000,
        test_subset=2000
    )

    results = []

    # --------------------------------------------------------
    # 实验 1：全精度基准网络
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("[实验 1] 全精度基准网络（SimpleCNN，FP32）")
    print("="*60)

    fp32_model = SimpleCNN(num_classes=10)
    fp32_model, fp32_acc = train_model(
        fp32_model, train_loader, test_loader,
        num_epochs=10, lr=0.01, device=device
    )

    fp32_size = get_model_size_mb(fp32_model.to('cpu'))
    fp32_time = measure_inference_time(fp32_model.to('cpu'), device='cpu')
    fp32_params, _ = count_parameters(fp32_model)

    print(f"\n全精度网络：精度 {fp32_acc:.2f}%，大小 {fp32_size:.2f} MB，时间 {fp32_time:.1f} ms")
    results.append(('全精度 FP32 (SimpleCNN)', fp32_acc, fp32_size, fp32_time, fp32_params, '-'))

    # --------------------------------------------------------
    # 实验 2：仅权重二值化（BinaryConnect 风格）
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("[实验 2] 仅权重二值化（BinaryConnect 风格，无缩放因子）")
    print("  前向传播使用 Sign(W)，反向传播使用 STE")
    print("="*60)

    binary_weight_model = BinaryNet(
        num_classes=10,
        use_scaling=False,       # 不使用缩放因子
        binary_activation=False  # 只二值化权重，不二值化激活
    )
    binary_weight_model, bw_acc = train_binary_network(
        binary_weight_model, train_loader, test_loader,
        num_epochs=15, lr=0.001, device=device
    )

    bw_theoretical_size, bw_actual_size = estimate_binary_model_size(binary_weight_model.to('cpu'))
    bw_time = measure_inference_time(binary_weight_model.to('cpu'), device='cpu')
    _, _, bw_compression = count_binary_model_bits(binary_weight_model)

    print(f"\n仅权重二值化：精度 {bw_acc:.2f}%")
    print(f"  实际 PyTorch 大小: {bw_actual_size:.2f} MB（FP32 存储）")
    print(f"  理论二值化大小: {bw_theoretical_size:.4f} MB（1-bit 存储）")
    print(f"  理论压缩比: {bw_compression:.1f}×")
    results.append((
        '仅权重二值化（BinaryConnect）',
        bw_acc, bw_theoretical_size, bw_time, fp32_params,
        f'{bw_compression:.1f}×（理论）'
    ))

    # --------------------------------------------------------
    # 实验 3：权重 + 缩放因子（XNOR-Net 风格）
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("[实验 3] 带缩放因子的二值化（XNOR-Net 风格）")
    print("  W ≈ α × Sign(W)，α = ||W||₁ / n")
    print("="*60)

    xnor_model = BinaryNet(
        num_classes=10,
        use_scaling=True,        # 使用 XNOR-Net 缩放因子
        binary_activation=False
    )
    xnor_model, xnor_acc = train_binary_network(
        xnor_model, train_loader, test_loader,
        num_epochs=15, lr=0.001, device=device
    )

    xnor_theoretical_size, xnor_actual_size = estimate_binary_model_size(xnor_model.to('cpu'))
    xnor_time = measure_inference_time(xnor_model.to('cpu'), device='cpu')
    _, _, xnor_compression = count_binary_model_bits(xnor_model)

    print(f"\nXNOR-Net 风格：精度 {xnor_acc:.2f}%（比无缩放: {xnor_acc-bw_acc:+.2f}%）")
    results.append((
        'XNOR-Net 风格（权重二值+缩放）',
        xnor_acc, xnor_theoretical_size, xnor_time, fp32_params,
        f'{xnor_compression:.1f}×（理论）'
    ))

    # --------------------------------------------------------
    # 实验 4：权重 + 激活都二值化（完全 BNN）
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("[实验 4] 完全二值化网络（BNN：权重 + 激活都二值化）")
    print("  更激进的二值化，精度通常更低")
    print("="*60)

    bnn_model = BinaryNet(
        num_classes=10,
        use_scaling=True,
        binary_activation=True   # 同时二值化激活值
    )
    bnn_model, bnn_acc = train_binary_network(
        bnn_model, train_loader, test_loader,
        num_epochs=15, lr=0.001, device=device
    )

    bnn_theoretical_size, _ = estimate_binary_model_size(bnn_model.to('cpu'))
    bnn_time = measure_inference_time(bnn_model.to('cpu'), device='cpu')

    print(f"\n完全 BNN：精度 {bnn_acc:.2f}%（激活也二值化通常精度更低）")
    results.append((
        '完全 BNN（权重+激活都二值化）',
        bnn_acc, bnn_theoretical_size, bnn_time, fp32_params,
        f'{xnor_compression:.1f}×（理论）'
    ))

    # --------------------------------------------------------
    # 汇总对比
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("二值化实验汇总对比")
    print("="*60)

    table_data = []
    base_acc, base_size, base_time = fp32_acc, fp32_size, fp32_time
    for name, acc, size, time, params, compress in results:
        acc_delta = "基准" if name == results[0][0] else f"{acc - base_acc:+.2f}%"
        speedup = "1×" if name == results[0][0] else f"{base_time/max(time, 0.001):.1f}×"

        table_data.append([
            name,
            f"{acc:.2f}%",
            acc_delta,
            f"{size:.4f} MB",
            compress,
            f"{time:.1f} ms",
            speedup,
        ])

    headers = ["方法", "精度", "精度变化", "大小(理论)", "压缩比", "推理时间", "加速比"]
    print_comparison_table(table_data, headers)

    print("\n说明：")
    print("  - 大小显示的是理论二值化存储大小（如果用专用 1-bit 存储格式）")
    print("  - 实际 PyTorch 仍使用 FP32 存储，因为 PyTorch 不直接支持 1-bit 张量")
    print("  - 真实的二值化加速需要专用的 XNOR/popcount 硬件指令支持")
    print(f"\n全精度模型大小: {base_size:.2f} MB（实际 FP32 存储）")
    print(f"二值化理论大小: {bnn_theoretical_size:.4f} MB（1-bit 存储）")
    print(f"理论压缩比: {base_size/max(bnn_theoretical_size, 1e-6):.1f}×")


if __name__ == '__main__':
    main()
