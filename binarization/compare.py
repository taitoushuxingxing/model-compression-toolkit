"""
二值化方法汇总对比脚本
运行所有二值化实验并打印综合对比表格

运行方式：
    python binarization/compare.py
"""

import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.models import SimpleCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table
)
from binarization.binary_net import BinaryNet, train_binary_network, estimate_binary_model_size
from binarization.binary_layers import count_binary_model_bits


def run_binarization_comparison(num_epochs=10, binary_epochs=15):
    """
    运行所有二值化实验

    参数：
        num_epochs: 全精度模型训练轮数
        binary_epochs: 二值化模型训练轮数（通常需要更多）

    返回：
        results: 实验结果列表
    """
    device = get_device()

    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=10000,
        test_subset=2000
    )

    results = []

    # --------------------------------------------------------
    # 1. 全精度基准
    # --------------------------------------------------------
    print("\n[1] 全精度基准（FP32 SimpleCNN）...")
    fp32_model = SimpleCNN(num_classes=10)
    fp32_model, fp32_acc = train_model(
        fp32_model, train_loader, test_loader,
        num_epochs=num_epochs, lr=0.01, device=device, verbose=False
    )
    fp32_size = get_model_size_mb(fp32_model.to('cpu'))
    fp32_time = measure_inference_time(fp32_model.to('cpu'), device='cpu')
    print(f"  精度: {fp32_acc:.2f}%，大小: {fp32_size:.2f} MB")

    results.append({
        'name': '全精度 FP32',
        'acc': fp32_acc,
        'size_theoretical': fp32_size,
        'size_actual': fp32_size,
        'time': fp32_time,
        'compression': '1×',
    })

    # --------------------------------------------------------
    # 2. 仅权重二值化（无缩放）
    # --------------------------------------------------------
    print("\n[2] 仅权重二值化（BinaryConnect）...")
    bc_model = BinaryNet(num_classes=10, use_scaling=False, binary_activation=False)
    bc_model, bc_acc = train_binary_network(
        bc_model, train_loader, test_loader,
        num_epochs=binary_epochs, lr=0.001, device=device
    )
    bc_theoretical, bc_actual = estimate_binary_model_size(bc_model.to('cpu'))
    bc_time = measure_inference_time(bc_model.to('cpu'), device='cpu')
    _, _, bc_compression = count_binary_model_bits(bc_model)
    print(f"  精度: {bc_acc:.2f}%，理论大小: {bc_theoretical:.4f} MB（{bc_compression:.1f}×压缩）")

    results.append({
        'name': '仅权重二值化（BinaryConnect）',
        'acc': bc_acc,
        'size_theoretical': bc_theoretical,
        'size_actual': bc_actual,
        'time': bc_time,
        'compression': f'{bc_compression:.1f}×',
    })

    # --------------------------------------------------------
    # 3. 带缩放因子（XNOR-Net 风格）
    # --------------------------------------------------------
    print("\n[3] XNOR-Net 风格（权重二值+缩放因子）...")
    xnor_model = BinaryNet(num_classes=10, use_scaling=True, binary_activation=False)
    xnor_model, xnor_acc = train_binary_network(
        xnor_model, train_loader, test_loader,
        num_epochs=binary_epochs, lr=0.001, device=device
    )
    xnor_theoretical, xnor_actual = estimate_binary_model_size(xnor_model.to('cpu'))
    xnor_time = measure_inference_time(xnor_model.to('cpu'), device='cpu')
    _, _, xnor_compression = count_binary_model_bits(xnor_model)
    print(f"  精度: {xnor_acc:.2f}%，理论大小: {xnor_theoretical:.4f} MB")

    results.append({
        'name': 'XNOR-Net 风格（带缩放因子）',
        'acc': xnor_acc,
        'size_theoretical': xnor_theoretical,
        'size_actual': xnor_actual,
        'time': xnor_time,
        'compression': f'{xnor_compression:.1f}×',
    })

    # --------------------------------------------------------
    # 4. 完全 BNN（权重+激活都二值化）
    # --------------------------------------------------------
    print("\n[4] 完全 BNN（权重+激活都二值化）...")
    bnn_model = BinaryNet(num_classes=10, use_scaling=True, binary_activation=True)
    bnn_model, bnn_acc = train_binary_network(
        bnn_model, train_loader, test_loader,
        num_epochs=binary_epochs, lr=0.001, device=device
    )
    bnn_theoretical, bnn_actual = estimate_binary_model_size(bnn_model.to('cpu'))
    bnn_time = measure_inference_time(bnn_model.to('cpu'), device='cpu')
    print(f"  精度: {bnn_acc:.2f}%，理论大小: {bnn_theoretical:.4f} MB")

    results.append({
        'name': '完全 BNN（权重+激活二值化）',
        'acc': bnn_acc,
        'size_theoretical': bnn_theoretical,
        'size_actual': bnn_actual,
        'time': bnn_time,
        'compression': f'{bc_compression:.1f}×',
    })

    return results


def print_binarization_summary(results):
    """打印汇总对比表格"""
    print("\n" + "="*90)
    print("二值化方法综合对比")
    print("="*90)

    base = results[0]
    table_data = []

    for r in results:
        acc_delta = "基准" if r == base else f"{r['acc'] - base['acc']:+.2f}%"
        speed_ratio = "1×" if r == base else f"{base['time']/max(r['time'], 0.001):.1f}×"

        table_data.append([
            r['name'],
            f"{r['acc']:.2f}%",
            acc_delta,
            f"{r['size_actual']:.2f} MB（实际）",
            f"{r['size_theoretical']:.4f} MB（理论）",
            r['compression'],
            f"{r['time']:.1f} ms",
            speed_ratio,
        ])

    headers = ["方法", "精度", "精度变化", "实际大小", "理论大小", "理论压缩", "推理时间", "加速比"]
    print_comparison_table(table_data, headers)

    print("\n关键结论：")
    print("  1. 二值化精度损失：相比全精度通常损失 5-15%，复杂任务上更多")
    print("  2. 带缩放因子（XNOR-Net）通常比简单 Sign 精度更高")
    print("  3. 权重+激活都二值化（BNN）比只二值化权重精度更低，但计算更快")
    print("  4. 理论压缩比约 32×（1-bit vs FP32），需要专用硬件实现")
    print("  5. 首尾层保留全精度是工程最佳实践，可以显著减少精度损失")


def main():
    print("="*70)
    print("二值化方法汇总对比")
    print("="*70)

    results = run_binarization_comparison(num_epochs=10, binary_epochs=15)
    print_binarization_summary(results)


if __name__ == '__main__':
    main()
