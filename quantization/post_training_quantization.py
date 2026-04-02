"""
训练后量化（Post-Training Quantization, PTQ）示例
演示 PyTorch 的动态量化和静态量化，并与 FP32 基准进行对比

运行方式：
    python quantization/post_training_quantization.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn

# 将项目根目录加入路径，以便导入 common 模块
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders, get_calibration_loader
from common.models import SimpleCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table
)


# ============================================================
# 量化专用模型定义
# 静态量化需要在模型中插入 QuantStub 和 DeQuantStub
# ============================================================

class QuantizableCNN(nn.Module):
    """
    支持静态量化的 CNN 模型
    在模型头部插入 QuantStub（标记量化输入）
    在模型尾部插入 DeQuantStub（标记反量化输出）
    """

    def __init__(self, num_classes=10):
        super(QuantizableCNN, self).__init__()

        # 量化桩：将输入从 FP32 转换为量化格式
        self.quant = torch.quantization.QuantStub()

        # 第一个卷积块
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 第二个卷积块
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # 第三个卷积块
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # 全连接层
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

        # 反量化桩：将量化格式的输出转换回 FP32
        self.dequant = torch.quantization.DeQuantStub()

    def forward(self, x):
        # 输入量化
        x = self.quant(x)

        # 注意：静态量化不支持 F.relu，需用 nn.ReLU()
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))

        x = x.reshape(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        # 输出反量化
        x = self.dequant(x)
        return x

    def fuse_model(self):
        """
        融合卷积-BN-ReLU 层（提升量化精度和推理速度）
        融合后，三个连续算子合并为一个，减少量化误差的传播
        """
        torch.quantization.fuse_modules(
            self, ['conv1', 'bn1', 'relu'], inplace=True
        )
        torch.quantization.fuse_modules(
            self, ['conv2', 'bn2', 'relu'], inplace=True
        )
        torch.quantization.fuse_modules(
            self, ['conv3', 'bn3', 'relu'], inplace=True
        )


def train_baseline_model(train_loader, test_loader, device, num_epochs=5):
    """
    训练 FP32 基准模型

    参数：
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        device: 运行设备
        num_epochs: 训练轮数

    返回：
        model: 训练好的 FP32 模型
        fp32_acc: 基准精度
    """
    print("\n" + "="*60)
    print("第一步：训练 FP32 基准模型")
    print("="*60)

    model = SimpleCNN(num_classes=10)
    model, fp32_acc = train_model(
        model, train_loader, test_loader,
        num_epochs=num_epochs, lr=0.01, device=device
    )
    print(f"\n基准模型训练完成，最优精度: {fp32_acc:.2f}%")
    return model, fp32_acc


def dynamic_quantization(fp32_model):
    """
    动态量化（Dynamic Quantization）
    特点：
    - 权重在推理前静态量化为 INT8
    - 激活值在每次推理时动态量化
    - 无需校准数据，直接量化
    - 适合 Linear、LSTM 等层
    - 对 Conv2d 效果有限（PyTorch 动态量化主要支持 Linear/LSTM）

    参数：
        fp32_model: FP32 浮点模型

    返回：
        quantized_model: 量化后的模型
    """
    print("\n" + "-"*50)
    print("动态量化（Dynamic Quantization）")
    print("-"*50)

    # 深拷贝模型，避免修改原始模型
    model_to_quantize = copy.deepcopy(fp32_model)
    model_to_quantize.eval()

    # 使用 torch.quantization.quantize_dynamic 进行动态量化
    # qconfig_spec: 指定哪些层需要量化（这里量化所有 Linear 层）
    # dtype: 量化目标类型（torch.qint8 即 INT8）
    quantized_model = torch.quantization.quantize_dynamic(
        model_to_quantize,
        qconfig_spec={nn.Linear},  # 对 Linear 层进行动态量化
        dtype=torch.qint8           # 量化为 INT8
    )

    print("动态量化完成")
    return quantized_model


def static_quantization(fp32_model, calibration_loader, device='cpu'):
    """
    静态量化（Static Quantization）
    特点：
    - 权重和激活值都预先量化为 INT8
    - 需要校准数据来统计激活值分布
    - 推理时不需要动态量化激活值，速度更快
    - 需要模型支持量化（QuantStub/DeQuantStub）

    参数：
        fp32_model: FP32 浮点模型（需要是 QuantizableCNN）
        calibration_loader: 校准数据加载器
        device: 运行设备（静态量化只支持 CPU）

    返回：
        quantized_model: 量化后的模型
    """
    print("\n" + "-"*50)
    print("静态量化（Static Quantization）")
    print("-"*50)

    # 深拷贝模型
    model_fp32 = copy.deepcopy(fp32_model)
    model_fp32.eval()

    # 如果模型支持层融合，先融合（Conv+BN+ReLU → 单个算子）
    if hasattr(model_fp32, 'fuse_model'):
        model_fp32.fuse_model()
        print("层融合完成（Conv+BN+ReLU 已融合）")

    # 设置量化配置
    # fbgemm: Facebook 的量化后端，适合 x86 CPU
    # qnnpack: 适合 ARM 移动端 CPU
    backend = 'fbgemm'  # x86 CPU 用 fbgemm
    model_fp32.qconfig = torch.quantization.get_default_qconfig(backend)
    print(f"量化后端: {backend}")
    print(f"量化配置: {model_fp32.qconfig}")

    # 插入观察器（Observer）节点
    # 观察器在校准阶段收集激活值的统计信息（min/max 或直方图）
    torch.quantization.prepare(model_fp32, inplace=True)
    print("观察器已插入，开始校准...")

    # 校准过程：让观察器收集激活值统计信息
    # 注意：校准只需要前向传播，不需要计算损失或反向传播
    model_fp32.eval()
    with torch.no_grad():
        calibrated_batches = 0
        for inputs, _ in calibration_loader:
            inputs = inputs.to('cpu')  # 静态量化只在 CPU 上运行
            model_fp32(inputs)
            calibrated_batches += 1
            if calibrated_batches >= 10:  # 校准 10 个批次就足够了
                break
    print(f"校准完成（使用了 {calibrated_batches} 个批次）")

    # 将模型转换为量化模型
    # 此步骤将观察器替换为量化/反量化算子
    torch.quantization.convert(model_fp32, inplace=True)
    print("静态量化完成")

    return model_fp32


def main():
    """主函数：演示完整的训练后量化流程"""
    print("="*60)
    print("PyTorch 训练后量化（PTQ）示例")
    print("="*60)

    # 检测运行设备
    device = get_device()

    # --------------------------------------------------------
    # 加载数据集（使用小子集加速演示）
    # --------------------------------------------------------
    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=5000,    # 使用 5000 个训练样本（加速）
        test_subset=1000      # 使用 1000 个测试样本
    )
    calibration_loader = get_calibration_loader(num_samples=500)
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"测试集大小: {len(test_loader.dataset)}")

    # --------------------------------------------------------
    # 第一步：训练 FP32 基准模型
    # --------------------------------------------------------
    fp32_model, fp32_acc = train_baseline_model(
        train_loader, test_loader, device, num_epochs=5
    )

    # --------------------------------------------------------
    # 第二步：动态量化
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第二步：动态量化（Dynamic Quantization）")
    print("="*60)

    dynamic_model = dynamic_quantization(fp32_model)

    # 评估动态量化模型（量化推理只在 CPU 上运行）
    dynamic_acc, _ = evaluate_model(dynamic_model, test_loader, device='cpu')
    print(f"动态量化后精度: {dynamic_acc:.2f}%（FP32: {fp32_acc:.2f}%，变化: {dynamic_acc - fp32_acc:+.2f}%）")

    # --------------------------------------------------------
    # 第三步：静态量化（需要 QuantizableCNN）
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第三步：静态量化（Static Quantization）")
    print("="*60)

    # 重新训练一个支持量化的模型
    print("训练支持量化的 QuantizableCNN 模型...")
    quant_model = QuantizableCNN(num_classes=10)
    quant_model, quant_fp32_acc = train_model(
        quant_model, train_loader, test_loader,
        num_epochs=5, lr=0.01, device=device
    )
    print(f"QuantizableCNN FP32 精度: {quant_fp32_acc:.2f}%")

    # 进行静态量化（只在 CPU 上运行）
    static_model = static_quantization(quant_model.to('cpu'), calibration_loader)

    # 评估静态量化模型
    static_acc, _ = evaluate_model(static_model, test_loader, device='cpu')
    print(f"静态量化后精度: {static_acc:.2f}%（FP32: {quant_fp32_acc:.2f}%，变化: {static_acc - quant_fp32_acc:+.2f}%）")

    # --------------------------------------------------------
    # 第四步：对比各方法的精度、大小、速度
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第四步：性能对比")
    print("="*60)

    # 测量各模型的大小和推理速度
    fp32_size = get_model_size_mb(fp32_model)
    dynamic_size = get_model_size_mb(dynamic_model)
    static_size = get_model_size_mb(static_model)

    fp32_time = measure_inference_time(fp32_model.to('cpu'), device='cpu')
    dynamic_time = measure_inference_time(dynamic_model, device='cpu')
    static_time = measure_inference_time(static_model, device='cpu')

    # 打印对比表格
    print("\n量化方法对比结果：")
    results = [
        ["FP32 基准", f"{fp32_acc:.2f}%", f"{fp32_size:.2f} MB", f"{fp32_time:.1f} ms", "1.0×"],
        ["动态量化 (INT8)", f"{dynamic_acc:.2f}%", f"{dynamic_size:.2f} MB",
         f"{dynamic_time:.1f} ms", f"{fp32_size/dynamic_size:.1f}×"],
        ["静态量化 (INT8)", f"{static_acc:.2f}%", f"{static_size:.2f} MB",
         f"{static_time:.1f} ms", f"{fp32_size/static_size:.1f}×"],
    ]
    headers = ["方法", "精度", "模型大小", "推理时间(单张)", "压缩比"]
    print_comparison_table(results, headers)

    print("\n总结：")
    print(f"  动态量化：精度变化 {dynamic_acc - fp32_acc:+.2f}%，"
          f"大小缩减 {fp32_size/max(dynamic_size, 0.01):.1f}×，"
          f"速度提升 {fp32_time/max(dynamic_time, 0.001):.1f}×")
    print(f"  静态量化：精度变化 {static_acc - quant_fp32_acc:+.2f}%，"
          f"大小缩减 {fp32_size/max(static_size, 0.01):.1f}×，"
          f"速度提升 {fp32_time/max(static_time, 0.001):.1f}×")


if __name__ == '__main__':
    main()
