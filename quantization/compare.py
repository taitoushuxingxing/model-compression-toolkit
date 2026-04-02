"""
量化方法汇总对比脚本
运行所有量化实验并打印综合对比表格

运行方式：
    python quantization/compare.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders, get_calibration_loader
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table
)
from quantization.post_training_quantization import QuantizableCNN, static_quantization, dynamic_quantization
from quantization.quantization_aware_training import QATCompatibleCNN, prepare_qat_model, train_qat, convert_to_quantized


def run_all_quantization_experiments(num_epochs=5, qat_epochs=3):
    """
    运行所有量化实验并收集结果

    参数：
        num_epochs: 预训练轮数
        qat_epochs: QAT 微调轮数

    返回：
        results: 包含所有实验结果的列表
    """
    device = get_device()

    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=5000,
        test_subset=1000
    )
    calibration_loader = get_calibration_loader(num_samples=500)

    results = []

    # --------------------------------------------------------
    # 1. FP32 基准
    # --------------------------------------------------------
    print("\n[1/4] 训练 FP32 基准模型...")
    fp32_model = QuantizableCNN(num_classes=10)
    fp32_model, fp32_acc = train_model(
        fp32_model, train_loader, test_loader,
        num_epochs=num_epochs, lr=0.01, device=device, verbose=False
    )
    fp32_size = get_model_size_mb(fp32_model.to('cpu'))
    fp32_time = measure_inference_time(fp32_model.to('cpu'), device='cpu')

    results.append({
        'name': 'FP32 基准',
        'acc': fp32_acc,
        'size': fp32_size,
        'time': fp32_time,
    })
    print(f"  FP32 精度: {fp32_acc:.2f}%，大小: {fp32_size:.2f} MB，时间: {fp32_time:.1f} ms")

    # --------------------------------------------------------
    # 2. 动态量化
    # --------------------------------------------------------
    print("\n[2/4] 动态量化...")
    dynamic_model = dynamic_quantization(fp32_model)
    dynamic_acc, _ = evaluate_model(dynamic_model, test_loader, device='cpu')
    dynamic_size = get_model_size_mb(dynamic_model)
    dynamic_time = measure_inference_time(dynamic_model, device='cpu')

    results.append({
        'name': '动态量化 (INT8)',
        'acc': dynamic_acc,
        'size': dynamic_size,
        'time': dynamic_time,
    })
    print(f"  动态量化精度: {dynamic_acc:.2f}%，大小: {dynamic_size:.2f} MB，时间: {dynamic_time:.1f} ms")

    # --------------------------------------------------------
    # 3. 静态量化
    # --------------------------------------------------------
    print("\n[3/4] 静态量化（带校准）...")
    static_model = static_quantization(copy.deepcopy(fp32_model).to('cpu'), calibration_loader)
    static_acc, _ = evaluate_model(static_model, test_loader, device='cpu')
    static_size = get_model_size_mb(static_model)
    static_time = measure_inference_time(static_model, device='cpu')

    results.append({
        'name': '静态量化 (INT8)',
        'acc': static_acc,
        'size': static_size,
        'time': static_time,
    })
    print(f"  静态量化精度: {static_acc:.2f}%，大小: {static_size:.2f} MB，时间: {static_time:.1f} ms")

    # --------------------------------------------------------
    # 4. QAT
    # --------------------------------------------------------
    print("\n[4/4] 量化感知训练（QAT）...")
    qat_model = QATCompatibleCNN(num_classes=10)
    qat_model, _ = train_model(
        qat_model, train_loader, test_loader,
        num_epochs=num_epochs, lr=0.01, device=device, verbose=False
    )
    qat_model = prepare_qat_model(qat_model, backend='fbgemm')
    qat_model, _ = train_qat(
        qat_model, train_loader, test_loader,
        num_epochs=qat_epochs, lr=0.001, device=device
    )
    int8_model = convert_to_quantized(qat_model.to('cpu'))
    qat_acc, _ = evaluate_model(int8_model, test_loader, device='cpu')
    qat_size = get_model_size_mb(int8_model)
    qat_time = measure_inference_time(int8_model, device='cpu')

    results.append({
        'name': 'QAT (INT8)',
        'acc': qat_acc,
        'size': qat_size,
        'time': qat_time,
    })
    print(f"  QAT 精度: {qat_acc:.2f}%，大小: {qat_size:.2f} MB，时间: {qat_time:.1f} ms")

    return results, fp32_size, fp32_time


def print_summary_table(results, fp32_size, fp32_time):
    """打印汇总对比表格"""
    print("\n" + "="*80)
    print("量化方法综合对比表格")
    print("="*80)

    table_data = []
    for r in results:
        name = r['name']
        acc = r['acc']
        size = r['size']
        time = r['time']

        if name == 'FP32 基准':
            acc_delta = "基准"
            compression = "1×"
            speedup = "1×"
        else:
            acc_delta = f"{acc - results[0]['acc']:+.2f}%"
            compression = f"{fp32_size / max(size, 0.01):.1f}×"
            speedup = f"{fp32_time / max(time, 0.001):.1f}×"

        table_data.append([
            name,
            f"{acc:.2f}%",
            acc_delta,
            f"{size:.2f} MB",
            compression,
            f"{time:.1f} ms",
            speedup,
        ])

    headers = ["方法", "精度", "精度变化", "模型大小", "压缩比", "推理时间", "加速比"]
    print_comparison_table(table_data, headers)

    print("\n说明：")
    print("  - 精度变化：与 FP32 基准相比的精度差异（负值表示精度下降）")
    print("  - 压缩比：FP32 大小 / 量化后大小（越大越好）")
    print("  - 加速比：FP32 推理时间 / 量化后推理时间（越大越好）")
    print("  - QAT 通常比 PTQ 精度更高，但需要额外的训练成本")


def main():
    print("="*80)
    print("量化方法汇总对比")
    print("="*80)
    print("将运行以下实验：")
    print("  1. FP32 基准模型")
    print("  2. 动态量化（Dynamic Quantization）")
    print("  3. 静态量化（Static Quantization with Calibration）")
    print("  4. 量化感知训练（QAT）")

    results, fp32_size, fp32_time = run_all_quantization_experiments(
        num_epochs=5, qat_epochs=3
    )

    print_summary_table(results, fp32_size, fp32_time)


if __name__ == '__main__':
    main()
