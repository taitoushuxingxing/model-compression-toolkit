"""
量化感知训练（Quantization-Aware Training, QAT）示例
在训练过程中模拟量化误差，让模型学会适应量化，获得更高的量化精度

运行方式：
    python quantization/quantization_aware_training.py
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
    train_one_epoch
)


class QATCompatibleCNN(nn.Module):
    """
    支持量化感知训练的 CNN 模型
    关键点：
    1. 使用 nn.ReLU()（实例形式），不用 F.relu（函数形式）
    2. 添加 QuantStub 和 DeQuantStub
    3. 实现 fuse_model 方法进行层融合
    """

    def __init__(self, num_classes=10):
        super(QATCompatibleCNN, self).__init__()

        # 量化桩
        self.quant = torch.quantization.QuantStub()

        # 卷积块
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(2, 2)

        # 全连接层
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.relu4 = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 128)
        self.relu5 = nn.ReLU()
        self.fc3 = nn.Linear(128, num_classes)

        # 反量化桩
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)

        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))

        x = x.reshape(x.size(0), -1)
        x = self.relu4(self.fc1(x))
        x = self.dropout(x)
        x = self.relu5(self.fc2(x))
        x = self.fc3(x)

        x = self.dequant(x)
        return x

    def fuse_model(self):
        """
        层融合：Conv + BN + ReLU → 单一算子
        融合后减少量化误差传播，提升精度和速度
        """
        # 融合卷积块（Conv, BN, ReLU 三元组）
        torch.quantization.fuse_modules(
            self, [['conv1', 'bn1', 'relu1'],
                   ['conv2', 'bn2', 'relu2'],
                   ['conv3', 'bn3', 'relu3']],
            inplace=True
        )
        print("层融合完成（Conv+BN+ReLU → 融合算子）")


def prepare_qat_model(model, backend='fbgemm'):
    """
    准备 QAT 模型：插入伪量化节点（FakeQuantize）

    伪量化节点的作用：
    - 前向传播：模拟量化效果（将值量化再反量化，引入量化误差）
    - 反向传播：使用 STE（直通估计器）传递梯度

    参数：
        model: FP32 模型（需要有 QuantStub/DeQuantStub）
        backend: 量化后端

    返回：
        qat_model: 插入了伪量化节点的模型
    """
    qat_model = copy.deepcopy(model)
    qat_model.train()

    # 层融合（必须在 prepare_qat 之前进行）
    if hasattr(qat_model, 'fuse_model'):
        qat_model.fuse_model()

    # 设置 QAT 量化配置
    # get_default_qat_qconfig 返回适合 QAT 的量化配置
    # 包括用于权重和激活值的 FakeQuantize 模块
    qat_model.qconfig = torch.quantization.get_default_qat_qconfig(backend)
    print(f"QAT 量化配置（后端: {backend}）: {qat_model.qconfig}")

    # 插入伪量化节点
    # prepare_qat 会在模型的指定位置插入 FakeQuantize 模块
    torch.quantization.prepare_qat(qat_model, inplace=True)
    print("伪量化节点已插入，模型准备好进行 QAT 训练")

    return qat_model


def train_qat(qat_model, train_loader, test_loader, num_epochs=3, lr=0.001, device='cpu'):
    """
    执行量化感知训练（QAT）

    QAT 训练策略：
    1. 通常使用比普通训练小 10x 的学习率（微调而非从头训练）
    2. 可以先用 FP32 预训练，再做 QAT 微调
    3. 训练后期可以冻结 BN 统计量和量化参数

    参数：
        qat_model: 已插入伪量化节点的模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        num_epochs: 训练轮数
        lr: 学习率
        device: 运行设备

    返回：
        qat_model: 训练好的 QAT 模型
        best_acc: 最优精度
    """
    print(f"\nQAT 训练 {num_epochs} 个 epoch，学习率: {lr}")

    qat_model = qat_model.to(device)

    # 使用较小的学习率进行微调
    optimizer = torch.optim.Adam(qat_model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        # 训练模式
        qat_model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = qat_model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        train_acc = 100.0 * correct / total
        train_loss = total_loss / total
        scheduler.step()

        # 评估（eval 模式下 FakeQuantize 使用学到的量化参数）
        qat_model.eval()
        test_acc, _ = evaluate_model(qat_model, test_loader, device=device)

        if test_acc > best_acc:
            best_acc = test_acc
            best_model_state = copy.deepcopy(qat_model.state_dict())

        print(f"  QAT Epoch [{epoch+1}/{num_epochs}] "
              f"训练损失: {train_loss:.4f} 训练精度: {train_acc:.2f}% "
              f"测试精度: {test_acc:.2f}%")

    if best_model_state:
        qat_model.load_state_dict(best_model_state)

    return qat_model, best_acc


def convert_to_quantized(qat_model):
    """
    将 QAT 模型转换为真正的量化模型

    参数：
        qat_model: 训练好的 QAT 模型（仍是 FP32，但有量化参数）

    返回：
        quantized_model: INT8 量化模型
    """
    quantized_model = copy.deepcopy(qat_model)
    quantized_model.eval()

    # convert 函数将 FakeQuantize 节点替换为真实的量化/反量化节点
    torch.quantization.convert(quantized_model, inplace=True)
    print("QAT 模型已转换为 INT8 量化模型")

    return quantized_model


def main():
    """主函数：演示量化感知训练完整流程"""
    print("="*60)
    print("量化感知训练（QAT）示例")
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
    # 第一步：训练 FP32 预训练模型
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第一步：训练 FP32 预训练模型（作为 QAT 的初始化）")
    print("="*60)

    fp32_model = QATCompatibleCNN(num_classes=10)
    fp32_model, fp32_acc = train_model(
        fp32_model, train_loader, test_loader,
        num_epochs=5, lr=0.01, device=device
    )
    print(f"\n预训练完成，FP32 精度: {fp32_acc:.2f}%")

    # 也评估一次普通 PTQ 作为对比基准
    print("\n普通训练后量化（PTQ）作为对比基准...")
    ptq_model = copy.deepcopy(fp32_model)
    ptq_model.eval()
    ptq_model_fused = copy.deepcopy(ptq_model)
    if hasattr(ptq_model_fused, 'fuse_model'):
        ptq_model_fused.fuse_model()
    ptq_model_fused.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(ptq_model_fused, inplace=True)
    with torch.no_grad():
        for i, (inputs, _) in enumerate(train_loader):
            ptq_model_fused(inputs.to('cpu'))
            if i >= 5:
                break
    torch.quantization.convert(ptq_model_fused, inplace=True)
    ptq_acc, _ = evaluate_model(ptq_model_fused, test_loader, device='cpu')
    print(f"PTQ 精度: {ptq_acc:.2f}%")

    # --------------------------------------------------------
    # 第二步：量化感知训练
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第二步：量化感知训练（QAT）")
    print("  注意：使用预训练权重初始化，只需微调几个 epoch")
    print("="*60)

    # 准备 QAT 模型（插入伪量化节点）
    qat_model = prepare_qat_model(fp32_model, backend='fbgemm')

    # 在 device 上进行 QAT 训练
    qat_model, qat_train_acc = train_qat(
        qat_model, train_loader, test_loader,
        num_epochs=3, lr=0.001, device=device
    )
    print(f"\nQAT 训练完成，最优精度（含伪量化）: {qat_train_acc:.2f}%")

    # --------------------------------------------------------
    # 第三步：转换为真正的 INT8 量化模型
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第三步：转换为 INT8 量化模型")
    print("="*60)

    # 转换到 CPU 进行量化（PyTorch 量化推理只支持 CPU）
    qat_model_cpu = qat_model.to('cpu')
    int8_model = convert_to_quantized(qat_model_cpu)

    # 评估 INT8 模型
    int8_acc, _ = evaluate_model(int8_model, test_loader, device='cpu')
    print(f"INT8 量化后精度: {int8_acc:.2f}%（FP32: {fp32_acc:.2f}%）")

    # --------------------------------------------------------
    # 第四步：对比结果
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第四步：性能对比")
    print("="*60)

    fp32_size = get_model_size_mb(fp32_model.to('cpu'))
    int8_size = get_model_size_mb(int8_model)

    fp32_time = measure_inference_time(fp32_model.to('cpu'), device='cpu')
    int8_time = measure_inference_time(int8_model, device='cpu')

    results = [
        ["FP32 预训练", f"{fp32_acc:.2f}%", f"{fp32_size:.2f} MB",
         f"{fp32_time:.1f} ms", "基准"],
        ["PTQ（直接量化）", f"{ptq_acc:.2f}%", f"{get_model_size_mb(ptq_model_fused):.2f} MB",
         f"{measure_inference_time(ptq_model_fused, device='cpu'):.1f} ms",
         f"{fp32_size/max(get_model_size_mb(ptq_model_fused), 0.01):.1f}×"],
        ["QAT（量化感知训练）", f"{int8_acc:.2f}%", f"{int8_size:.2f} MB",
         f"{int8_time:.1f} ms", f"{fp32_size/max(int8_size, 0.01):.1f}×"],
    ]

    headers = ["方法", "精度", "模型大小", "推理时间(单张)", "压缩比"]
    print("\nQAT vs PTQ 对比结果：")
    print_comparison_table(results, headers)

    print("\n总结：")
    print(f"  PTQ：精度 {ptq_acc:.2f}%（相比FP32: {ptq_acc-fp32_acc:+.2f}%）")
    print(f"  QAT：精度 {int8_acc:.2f}%（相比FP32: {int8_acc-fp32_acc:+.2f}%）")
    print(f"  QAT 比 PTQ 精度高: {int8_acc - ptq_acc:+.2f}%（QAT 通常更好，因为模型在训练时适应了量化误差）")


if __name__ == '__main__':
    main()
