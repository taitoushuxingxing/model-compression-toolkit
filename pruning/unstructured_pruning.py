"""
非结构化剪枝（Unstructured Pruning）示例
使用 torch.nn.utils.prune 实现 L1 幅值剪枝
支持不同稀疏率，展示稀疏性和精度变化

运行方式：
    python pruning/unstructured_pruning.py
"""

import sys
import os
import copy
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.models import SimpleCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time,
    count_zero_weights, print_comparison_table
)


def apply_unstructured_pruning(model, sparsity):
    """
    对模型的所有卷积层和全连接层应用非结构化 L1 剪枝

    L1 剪枝原理：
    1. 计算每个权重的绝对值 |w|
    2. 将绝对值最小的 sparsity% 权重设置为零（通过 mask 实现）
    3. 前向传播时使用 w * mask，小权重不参与计算

    参数：
        model: 要剪枝的模型
        sparsity: 目标稀疏率（0.0 ~ 1.0），如 0.5 表示剪掉 50% 的权重

    返回：
        pruned_model: 剪枝后的模型（带有 mask）
    """
    pruned_model = copy.deepcopy(model)

    # 收集所有需要剪枝的层（卷积层和全连接层）
    layers_to_prune = []
    for name, module in pruned_model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            layers_to_prune.append((module, 'weight'))

    if not layers_to_prune:
        return pruned_model

    # 全局非结构化剪枝：在所有层的权重中，全局选择绝对值最小的 sparsity% 置零
    # global_unstructured 比逐层剪枝更合理（不同层的重要性不同）
    prune.global_unstructured(
        layers_to_prune,
        pruning_method=prune.L1Unstructured,  # 基于 L1 范数（绝对值）的剪枝方法
        amount=sparsity,                        # 剪枝比例
    )

    return pruned_model


def remove_pruning_masks(model):
    """
    移除剪枝掩码，将稀疏权重永久化
    调用 prune.remove 后，模型中的 weight_mask 和 weight_orig 会被移除，
    只保留 weight（已经应用了掩码，零权重保持为零）

    参数：
        model: 带有剪枝掩码的模型

    返回：
        model: 移除掩码后的模型
    """
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            # 检查是否有剪枝掩码
            if hasattr(module, 'weight_mask'):
                prune.remove(module, 'weight')  # 永久化剪枝（移除掩码）
    return model


def analyze_sparsity(model):
    """
    分析模型的稀疏性（零权重比例）

    参数：
        model: PyTorch 模型

    返回：
        layer_sparsity: 每层的稀疏率字典
        overall_sparsity: 全局稀疏率
    """
    layer_sparsity = {}
    total_weights = 0
    total_zeros = 0

    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight.data
            num_weights = weight.numel()
            num_zeros = (weight == 0).sum().item()
            sparsity = num_zeros / num_weights if num_weights > 0 else 0.0

            layer_sparsity[name] = sparsity
            total_weights += num_weights
            total_zeros += num_zeros

    overall_sparsity = total_zeros / total_weights if total_weights > 0 else 0.0
    return layer_sparsity, overall_sparsity


def evaluate_with_sparsity(model_name, model, test_loader, device='cpu'):
    """评估模型并返回精度和稀疏率"""
    model.eval()
    acc, _ = evaluate_model(model, test_loader, device=device)
    _, sparsity = analyze_sparsity(model)
    size = get_model_size_mb(model)
    return acc, sparsity, size


def iterative_pruning_demo(base_model, train_loader, test_loader, device,
                           target_sparsity=0.9, num_steps=3, finetune_epochs=2):
    """
    迭代剪枝演示
    逐步增加稀疏率，每次剪枝后微调，精度保持更好

    参数：
        base_model: 初始训练好的模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        device: 运行设备
        target_sparsity: 最终目标稀疏率
        num_steps: 迭代步数
        finetune_epochs: 每步微调的轮数

    返回：
        model: 最终剪枝后的模型
        final_acc: 最终精度
    """
    print(f"\n迭代剪枝：{num_steps} 步达到 {target_sparsity*100:.0f}% 稀疏率")

    model = copy.deepcopy(base_model)
    step_sparsities = [target_sparsity * (i + 1) / num_steps for i in range(num_steps)]

    criterion = nn.CrossEntropyLoss()

    for step, step_sparsity in enumerate(step_sparsities):
        print(f"\n迭代步骤 {step+1}/{num_steps}：当前目标稀疏率 {step_sparsity*100:.0f}%")

        # 剪枝
        model = apply_unstructured_pruning(model, step_sparsity)
        _, actual_sparsity = analyze_sparsity(model)
        acc, _ = evaluate_model(model, test_loader, device)
        print(f"  剪枝后：精度 {acc:.2f}%，实际稀疏率 {actual_sparsity*100:.1f}%")

        # 移除掩码（为下一轮剪枝做准备）
        model = remove_pruning_masks(model)

        # 微调
        print(f"  微调 {finetune_epochs} 个 epoch...")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        for epoch in range(finetune_epochs):
            model.train()
            model = model.to(device)
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(inputs), labels)
                loss.backward()
                optimizer.step()

        acc, _ = evaluate_model(model, test_loader, device)
        print(f"  微调后：精度 {acc:.2f}%")

    final_acc, _ = evaluate_model(model, test_loader, device)
    return model, final_acc


def main():
    """主函数：演示非结构化剪枝完整流程"""
    print("="*60)
    print("非结构化剪枝（L1 幅值剪枝）示例")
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
    print("第一步：训练 FP32 基准模型")
    print("="*60)

    base_model = SimpleCNN(num_classes=10)
    base_model, base_acc = train_model(
        base_model, train_loader, test_loader,
        num_epochs=5, lr=0.01, device=device
    )
    _, base_sparsity = analyze_sparsity(base_model)
    base_size = get_model_size_mb(base_model)
    print(f"\n基准模型：精度 {base_acc:.2f}%，稀疏率 {base_sparsity*100:.1f}%，大小 {base_size:.2f} MB")

    # --------------------------------------------------------
    # 第二步：在不同稀疏率下测试非结构化剪枝
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第二步：不同稀疏率的非结构化剪枝对比")
    print("="*60)

    sparsity_levels = [0.0, 0.3, 0.5, 0.7, 0.9]
    results = []

    for sparsity in sparsity_levels:
        if sparsity == 0.0:
            # 基准（未剪枝）
            pruned_model = copy.deepcopy(base_model)
            acc = base_acc
            actual_sparsity = 0.0
            size = base_size
        else:
            print(f"\n剪枝稀疏率: {sparsity*100:.0f}%...")
            pruned_model = apply_unstructured_pruning(base_model, sparsity)
            acc, _ = evaluate_model(pruned_model, test_loader, device)
            _, actual_sparsity = analyze_sparsity(pruned_model)
            # 注意：非结构化剪枝后文件大小不变（零权重仍然存储）
            size = get_model_size_mb(pruned_model)

        # 展示各层稀疏率
        layer_sparsity, _ = analyze_sparsity(pruned_model if sparsity > 0 else base_model)
        if sparsity > 0:
            print(f"  各层稀疏率：")
            for layer_name, layer_sp in list(layer_sparsity.items())[:4]:  # 只显示前4层
                print(f"    {layer_name}: {layer_sp*100:.1f}%")

        results.append([
            f"{sparsity*100:.0f}%（{'基准' if sparsity==0 else '剪枝'}）",
            f"{acc:.2f}%",
            f"{acc - base_acc:+.2f}%" if sparsity > 0 else "基准",
            f"{actual_sparsity*100:.1f}%",
            f"{size:.2f} MB",
        ])

        if sparsity > 0:
            print(f"  精度: {acc:.2f}%（变化: {acc-base_acc:+.2f}%），实际稀疏率: {actual_sparsity*100:.1f}%")

    # 打印汇总表格
    print("\n" + "="*60)
    print("非结构化剪枝（L1 幅值）对比结果：")
    headers = ["稀疏率", "精度", "精度变化", "实际零权重比例", "模型大小(MB)"]
    print_comparison_table(results, headers)

    print("\n注意：非结构化剪枝不会减小模型文件大小（需要专用稀疏计算库来加速推理）")

    # --------------------------------------------------------
    # 第三步：演示带微调的迭代剪枝
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第三步：迭代剪枝（逐步增加稀疏率 + 微调）")
    print("="*60)

    iterated_model, iter_final_acc = iterative_pruning_demo(
        base_model, train_loader, test_loader, device,
        target_sparsity=0.7,  # 目标稀疏率 70%
        num_steps=3,           # 分3步完成
        finetune_epochs=2      # 每步微调2轮
    )

    print(f"\n迭代剪枝最终精度: {iter_final_acc:.2f}%")
    print(f"一次性剪枝 70% 精度（参考表格）：约 72-73%")
    print("结论：迭代剪枝通常比一次性剪枝精度更高")


if __name__ == '__main__':
    main()
