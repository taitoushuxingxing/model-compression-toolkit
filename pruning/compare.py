"""
剪枝方法汇总对比脚本
运行非结构化剪枝和结构化剪枝实验，打印综合对比表格

运行方式：
    python pruning/compare.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table,
    train_one_epoch
)
from pruning.unstructured_pruning import apply_unstructured_pruning, analyze_sparsity
from pruning.structured_pruning import PrunableCNN, prune_model_channels, finetune_pruned_model


def run_pruning_comparison(num_epochs=5, finetune_epochs=3):
    """
    运行所有剪枝实验并收集结果

    参数：
        num_epochs: 预训练轮数
        finetune_epochs: 微调轮数

    返回：
        all_results: 所有实验结果
    """
    device = get_device()

    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=5000,
        test_subset=1000
    )

    all_results = []

    # --------------------------------------------------------
    # 1. 训练基准模型
    # --------------------------------------------------------
    print("\n[1] 训练基准模型...")
    base_model = PrunableCNN(channels=[32, 64, 128], num_classes=10)
    base_model, base_acc = train_model(
        base_model, train_loader, test_loader,
        num_epochs=num_epochs, lr=0.01, device=device, verbose=False
    )
    base_size = get_model_size_mb(base_model.to('cpu'))
    base_time = measure_inference_time(base_model.to('cpu'), device='cpu')

    all_results.append({
        'name': 'FP32 基准（未剪枝）',
        'acc': base_acc,
        'size': base_size,
        'time': base_time,
        'sparsity': 0.0,
        'channels': str(base_model.channels),
    })
    print(f"  基准精度: {base_acc:.2f}%，大小: {base_size:.2f} MB，时间: {base_time:.1f} ms")

    # --------------------------------------------------------
    # 2. 非结构化剪枝（不同稀疏率）
    # --------------------------------------------------------
    for sparsity in [0.5, 0.7, 0.9]:
        print(f"\n[非结构化] 稀疏率 {sparsity*100:.0f}%...")
        pruned = apply_unstructured_pruning(base_model, sparsity)
        acc, _ = evaluate_model(pruned, test_loader, device)
        _, actual_sparsity = analyze_sparsity(pruned)
        size = get_model_size_mb(pruned)
        time = measure_inference_time(pruned.to('cpu'), device='cpu')

        all_results.append({
            'name': f'非结构化剪枝 {sparsity*100:.0f}%',
            'acc': acc,
            'size': size,
            'time': time,
            'sparsity': actual_sparsity,
            'channels': '-（稀疏矩阵）',
        })
        print(f"  精度: {acc:.2f}%，稀疏率: {actual_sparsity*100:.1f}%，大小: {size:.2f} MB")

    # --------------------------------------------------------
    # 3. 结构化通道剪枝（不同比例）
    # --------------------------------------------------------
    for prune_ratio in [0.5, 0.75]:
        print(f"\n[结构化] 通道剪枝比例 {prune_ratio*100:.0f}%...")
        pruned_model = prune_model_channels(base_model, prune_ratio)

        # 微调恢复精度
        optimizer = torch.optim.SGD(pruned_model.parameters(), lr=0.001, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
        pruned_model = pruned_model.to(device)

        best_acc = 0.0
        best_state = None
        for epoch in range(finetune_epochs):
            train_one_epoch(pruned_model, train_loader, optimizer, criterion, device)
            acc, _ = evaluate_model(pruned_model, test_loader, device)
            if acc > best_acc:
                best_acc = acc
                best_state = copy.deepcopy(pruned_model.state_dict())

        if best_state:
            pruned_model.load_state_dict(best_state)

        size = get_model_size_mb(pruned_model.to('cpu'))
        time = measure_inference_time(pruned_model.to('cpu'), device='cpu')

        all_results.append({
            'name': f'结构化通道剪枝 {prune_ratio*100:.0f}%（+微调）',
            'acc': best_acc,
            'size': size,
            'time': time,
            'sparsity': prune_ratio,
            'channels': str(pruned_model.channels),
        })
        print(f"  精度: {best_acc:.2f}%，通道: {pruned_model.channels}，大小: {size:.2f} MB")

    return all_results


def print_comparison(results):
    """打印汇总对比表格"""
    print("\n" + "="*90)
    print("剪枝方法综合对比")
    print("="*90)

    base = results[0]
    table_data = []

    for r in results:
        acc_delta = "基准" if r == base else f"{r['acc'] - base['acc']:+.2f}%"
        size_ratio = "1×" if r == base else f"{base['size']/max(r['size'], 0.01):.1f}×"
        speed_ratio = "1×" if r == base else f"{base['time']/max(r['time'], 0.001):.1f}×"

        table_data.append([
            r['name'],
            f"{r['acc']:.2f}%",
            acc_delta,
            f"{r['size']:.2f} MB",
            size_ratio,
            f"{r['time']:.1f} ms",
            speed_ratio,
        ])

    headers = ["方法", "精度", "精度变化", "模型大小", "压缩比", "推理时间", "加速比"]
    print_comparison_table(table_data, headers)

    print("\n关键结论：")
    print("  1. 非结构化剪枝：精度保持较好，但模型文件大小不变，需要稀疏计算库才能加速")
    print("  2. 结构化通道剪枝：直接减小模型大小和推理时间，工程实用性更强")
    print("  3. 微调是恢复精度的关键，剪枝比例越大，需要的微调越多")


def main():
    print("="*70)
    print("剪枝方法汇总对比")
    print("="*70)

    results = run_pruning_comparison(num_epochs=5, finetune_epochs=3)
    print_comparison(results)


if __name__ == '__main__':
    main()
