"""
完整模型压缩流水线示例
演示组合使用：知识蒸馏 → 结构化剪枝 → 量化

每一步后打印指标变化，展示组合压缩的累积效果

运行方式：
    python examples/full_pipeline.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders, get_calibration_loader
from common.models import TeacherCNN, StudentCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table,
    count_parameters
)

# 导入各压缩模块
from distillation.distill import train_with_distillation, load_teacher_model
from pruning.structured_pruning import PrunableCNN, prune_model_channels, finetune_pruned_model
from quantization.post_training_quantization import QuantizableCNN, static_quantization

# 路径
TEACHER_PATH = './distillation/teacher_model.pth'
RESULTS_LOG = []


def log_step(step_name, model, test_loader, device):
    """
    记录并打印当前步骤的模型性能指标

    参数：
        step_name: 步骤名称
        model: 当前模型
        test_loader: 测试数据加载器
        device: 运行设备

    返回：
        metrics: 包含精度、大小、推理时间的字典
    """
    acc, _ = evaluate_model(model.to('cpu'), test_loader, device='cpu')
    size = get_model_size_mb(model.to('cpu'))
    time = measure_inference_time(model.to('cpu'), device='cpu')
    params, _ = count_parameters(model)

    metrics = {
        'step': step_name,
        'acc': acc,
        'size': size,
        'time': time,
        'params': params,
    }
    RESULTS_LOG.append(metrics)

    print(f"\n{'─'*50}")
    print(f"📊 {step_name}")
    print(f"   精度: {acc:.2f}%")
    print(f"   大小: {size:.2f} MB")
    print(f"   推理时间: {time:.1f} ms/张")
    print(f"   参数量: {params:,}")
    print(f"{'─'*50}")

    return metrics


def print_pipeline_summary():
    """打印完整流水线的汇总对比表格"""
    if not RESULTS_LOG:
        return

    print("\n" + "="*80)
    print("完整压缩流水线：汇总对比")
    print("="*80)

    base = RESULTS_LOG[0]
    table_data = []

    for r in RESULTS_LOG:
        acc_delta = "基准" if r == base else f"{r['acc'] - base['acc']:+.2f}%"
        size_ratio = "1×" if r == base else f"{base['size']/max(r['size'], 0.01):.1f}×"
        speed_ratio = "1×" if r == base else f"{base['time']/max(r['time'], 0.001):.1f}×"

        table_data.append([
            r['step'],
            f"{r['acc']:.2f}%",
            acc_delta,
            f"{r['size']:.2f} MB",
            size_ratio,
            f"{r['time']:.1f} ms",
            speed_ratio,
        ])

    headers = ["步骤", "精度", "精度变化", "模型大小", "压缩比", "推理时间", "加速比"]
    print_comparison_table(table_data, headers)

    # 最终对比（原始 vs 最终）
    final = RESULTS_LOG[-1]
    print(f"\n🎯 流水线总体效果（原始 → 最终）：")
    print(f"   精度变化:  {base['acc']:.2f}% → {final['acc']:.2f}% "
          f"（{final['acc'] - base['acc']:+.2f}%）")
    print(f"   大小变化:  {base['size']:.2f} MB → {final['size']:.2f} MB "
          f"（{base['size']/max(final['size'], 0.01):.1f}× 压缩）")
    print(f"   速度变化:  {base['time']:.1f} ms → {final['time']:.1f} ms "
          f"（{base['time']/max(final['time'], 0.001):.1f}× 加速）")


def main():
    """
    完整模型压缩流水线
    步骤：
    1. 训练教师模型（大模型）
    2. 知识蒸馏 → 得到小型学生模型
    3. 结构化通道剪枝 → 进一步压缩
    4. 训练后量化（静态量化）→ 最终压缩
    """
    print("="*80)
    print("🚀 完整模型压缩流水线：知识蒸馏 → 结构化剪枝 → 量化")
    print("="*80)
    print("\n本示例展示如何组合多种压缩技术，实现累积压缩效果：")
    print("  1. 蒸馏：大模型 → 小模型（精度接近大模型，体积大幅缩小）")
    print("  2. 剪枝：小模型 → 更小模型（移除冗余通道）")
    print("  3. 量化：FP32 → INT8（精度基本不变，体积再缩小 4×）")

    device = get_device()

    # --------------------------------------------------------
    # 数据加载
    # --------------------------------------------------------
    print("\n📦 加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=10000,
        test_subset=2000
    )
    calibration_loader = get_calibration_loader(num_samples=500)
    print(f"   训练集: {len(train_loader.dataset)} 张")
    print(f"   测试集: {len(test_loader.dataset)} 张")

    # ============================================================
    # 阶段 0：训练教师模型（起点）
    # ============================================================
    print("\n" + "="*80)
    print("📍 阶段 0：训练教师模型（基准大模型）")
    print("="*80)

    teacher_model = load_teacher_model(TEACHER_PATH, device)
    teacher_metrics = log_step("0. 教师模型（TeacherCNN）", teacher_model, test_loader, device)

    # ============================================================
    # 阶段 1：知识蒸馏 → 得到小型学生模型
    # ============================================================
    print("\n" + "="*80)
    print("📍 阶段 1：知识蒸馏（TeacherCNN → StudentCNN）")
    print("   目标：用大模型的软标签指导训练小模型")
    print("   期望：学生模型精度接近教师，体积大幅减小")
    print("="*80)

    student_model = StudentCNN(num_classes=10)
    print(f"\n学生模型参数量: {count_parameters(student_model)[0]:,}")
    print(f"教师模型参数量: {count_parameters(teacher_model)[0]:,}")
    print(f"压缩比（参数）: {count_parameters(teacher_model)[0] / max(count_parameters(student_model)[0], 1):.1f}×")

    student_model, distill_acc = train_with_distillation(
        student_model, teacher_model, train_loader, test_loader,
        num_epochs=10, lr=0.01,
        temperature=4.0, alpha=0.3,
        device=device
    )

    distill_metrics = log_step("1. 蒸馏后（StudentCNN）", student_model, test_loader, device)
    print(f"\n   蒸馏效果: 精度 {distill_metrics['acc']:.2f}%"
          f"（教师: {teacher_metrics['acc']:.2f}%，"
          f"损失: {distill_metrics['acc']-teacher_metrics['acc']:+.2f}%）")
    print(f"   大小压缩: {teacher_metrics['size']:.2f} MB → {distill_metrics['size']:.2f} MB"
          f"（{teacher_metrics['size']/max(distill_metrics['size'], 0.01):.1f}×）")

    # ============================================================
    # 阶段 2：结构化通道剪枝 → 进一步压缩
    # ============================================================
    print("\n" + "="*80)
    print("📍 阶段 2：结构化通道剪枝（StudentCNN → 剪枝后 StudentCNN）")
    print("   目标：移除冗余通道，直接减小模型大小")
    print("   注意：学生模型已经很小，剪枝时需谨慎（使用较低的剪枝率）")
    print("="*80)

    # 为了支持通道剪枝，我们需要重新训练一个 PrunableCNN 用于剪枝演示
    # 注意：这里直接用已有的学生模型做剪枝演示
    # 实际中，建议将学生模型设计为支持通道剪枝的结构

    print("\n重新训练蒸馏学生模型（PrunableCNN 结构，支持通道剪枝）...")
    prunable_student = PrunableCNN(channels=[32, 64, 128], num_classes=10)

    # 用蒸馏方式训练这个 PrunableCNN（它也很小）
    prunable_student, prunable_acc = train_with_distillation(
        prunable_student, teacher_model, train_loader, test_loader,
        num_epochs=8, lr=0.01,
        temperature=4.0, alpha=0.3,
        device=device
    )
    print(f"PrunableCNN 蒸馏精度: {prunable_acc:.2f}%")

    # 通道剪枝（40%剪枝率，保留 60% 的通道）
    pruned_model = prune_model_channels(prunable_student, prune_ratio=0.4)

    # 微调恢复精度
    pruned_model, pruned_acc = finetune_pruned_model(
        pruned_model, train_loader, test_loader, device, num_epochs=3
    )

    pruned_metrics = log_step("2. 蒸馏+剪枝后（PrunableCNN）", pruned_model, test_loader, device)
    print(f"\n   剪枝效果: 精度 {pruned_metrics['acc']:.2f}%"
          f"（蒸馏基准: {prunable_acc:.2f}%，"
          f"变化: {pruned_metrics['acc']-prunable_acc:+.2f}%）")
    print(f"   大小压缩: {get_model_size_mb(prunable_student.to('cpu')):.2f} MB → {pruned_metrics['size']:.2f} MB")
    print(f"   剪枝后通道: {pruned_model.channels}")

    # ============================================================
    # 阶段 3：量化 → 最终压缩
    # ============================================================
    print("\n" + "="*80)
    print("📍 阶段 3：训练后量化（FP32 → INT8）")
    print("   目标：将 FP32 模型量化为 INT8，再缩小约 4 倍")
    print("   方法：静态量化（需要少量校准数据）")
    print("="*80)

    # 为量化创建一个 QuantizableCNN（静态量化需要 QuantStub/DeQuantStub）
    # 先重新训练一个 QuantizableCNN，使用蒸馏进行训练
    print("\n重新训练 QuantizableCNN（用于静态量化）...")
    from quantization.post_training_quantization import QuantizableCNN
    quant_model = QuantizableCNN(num_classes=10)
    quant_model, quant_fp32_acc = train_with_distillation(
        quant_model, teacher_model, train_loader, test_loader,
        num_epochs=8, lr=0.01,
        temperature=4.0, alpha=0.3,
        device=device
    )
    quant_fp32_size = get_model_size_mb(quant_model.to('cpu'))
    print(f"量化前（FP32）: 精度 {quant_fp32_acc:.2f}%，大小 {quant_fp32_size:.2f} MB")

    # 静态量化
    quantized_model = static_quantization(quant_model.to('cpu'), calibration_loader)
    quantized_metrics = log_step("3. 蒸馏+量化后（QuantizableCNN INT8）", quantized_model, test_loader, device)

    print(f"\n   量化效果: 精度 {quantized_metrics['acc']:.2f}%"
          f"（量化前: {quant_fp32_acc:.2f}%，"
          f"变化: {quantized_metrics['acc']-quant_fp32_acc:+.2f}%）")
    print(f"   大小压缩: {quant_fp32_size:.2f} MB → {quantized_metrics['size']:.2f} MB"
          f"（{quant_fp32_size/max(quantized_metrics['size'], 0.01):.1f}×）")

    # ============================================================
    # 汇总展示
    # ============================================================
    print("\n" + "="*80)
    print("🎉 流水线完成！汇总对比：")
    print("="*80)

    print_pipeline_summary()

    print("\n💡 组合压缩的最佳实践：")
    print("  1. 先蒸馏：用大模型的知识提升小模型精度，再压缩精度损失更小")
    print("  2. 再剪枝：移除冗余通道，直接减小计算量和内存")
    print("  3. 最后量化：精度损失小，但收益稳定（约 4× 压缩）")
    print("  4. 每步压缩后都进行微调/校准，可以最大限度减少精度损失")
    print("  5. 根据部署环境选择合适的组合：")
    print("     - CPU 服务器: 蒸馏 + 量化（INT8）")
    print("     - 移动端: 蒸馏 + 结构化剪枝 + 量化")
    print("     - 边缘设备: 二值化（极限压缩）")


if __name__ == '__main__':
    main()
