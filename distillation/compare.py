"""
知识蒸馏效果汇总对比脚本
对比教师模型、学生独立训练、蒸馏学生的完整性能

运行方式：
    python distillation/compare.py
"""

import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.models import TeacherCNN, StudentCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table,
    count_parameters
)
from distillation.distill import train_with_distillation, load_teacher_model, TEACHER_MODEL_PATH


def run_distillation_comparison(num_epochs=10):
    """
    运行知识蒸馏完整对比实验

    参数：
        num_epochs: 训练轮数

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
    # 1. 教师模型
    # --------------------------------------------------------
    print("\n[1] 加载/训练教师模型...")
    teacher = load_teacher_model(TEACHER_MODEL_PATH, device)
    teacher_acc, _ = evaluate_model(teacher, test_loader, device)
    teacher_size = get_model_size_mb(teacher.to('cpu'))
    teacher_time = measure_inference_time(teacher.to('cpu'), device='cpu')
    teacher_params, _ = count_parameters(teacher)

    results.append({
        'name': '教师模型 (TeacherCNN)',
        'acc': teacher_acc,
        'size': teacher_size,
        'time': teacher_time,
        'params': teacher_params,
    })
    print(f"  精度: {teacher_acc:.2f}%，大小: {teacher_size:.2f} MB")

    # --------------------------------------------------------
    # 2. 学生独立训练
    # --------------------------------------------------------
    print("\n[2] 学生独立训练...")
    student_vanilla = StudentCNN(num_classes=10)
    student_vanilla, vanilla_acc = train_model(
        student_vanilla, train_loader, test_loader,
        num_epochs=num_epochs, lr=0.01, device=device, verbose=False
    )
    vanilla_size = get_model_size_mb(student_vanilla.to('cpu'))
    vanilla_time = measure_inference_time(student_vanilla.to('cpu'), device='cpu')
    vanilla_params, _ = count_parameters(student_vanilla)

    results.append({
        'name': '学生独立训练 (StudentCNN)',
        'acc': vanilla_acc,
        'size': vanilla_size,
        'time': vanilla_time,
        'params': vanilla_params,
    })
    print(f"  精度: {vanilla_acc:.2f}%，大小: {vanilla_size:.2f} MB")

    # --------------------------------------------------------
    # 3. 蒸馏训练（不同温度）
    # --------------------------------------------------------
    for T in [2, 4, 8]:
        print(f"\n[3] 蒸馏训练（T={T}）...")
        student_kd = StudentCNN(num_classes=10)
        student_kd, kd_acc = train_with_distillation(
            student_kd, teacher, train_loader, test_loader,
            num_epochs=num_epochs, lr=0.01,
            temperature=T, alpha=0.3,
            device=device
        )
        kd_size = get_model_size_mb(student_kd.to('cpu'))
        kd_time = measure_inference_time(student_kd.to('cpu'), device='cpu')
        kd_params, _ = count_parameters(student_kd)

        results.append({
            'name': f'蒸馏训练 T={T} (StudentCNN+KD)',
            'acc': kd_acc,
            'size': kd_size,
            'time': kd_time,
            'params': kd_params,
        })
        print(f"  T={T} 蒸馏精度: {kd_acc:.2f}%，提升 vs 独立训练: {kd_acc-vanilla_acc:+.2f}%")

    return results


def print_comparison(results):
    """打印汇总对比表格"""
    print("\n" + "="*90)
    print("知识蒸馏综合对比")
    print("="*90)

    teacher = results[0]
    table_data = []

    for r in results:
        acc_vs_teacher = "基准" if r == teacher else f"{r['acc'] - teacher['acc']:+.2f}%"
        size_ratio = "1×" if r == teacher else f"{teacher['size']/max(r['size'], 0.01):.1f}×"
        speed_ratio = "1×" if r == teacher else f"{teacher['time']/max(r['time'], 0.001):.1f}×"

        table_data.append([
            r['name'],
            f"{r['acc']:.2f}%",
            acc_vs_teacher,
            f"{r['size']:.2f} MB",
            size_ratio,
            f"{r['time']:.1f} ms",
            speed_ratio,
            f"{r['params']:,}",
        ])

    headers = ["模型", "精度", "vs教师", "大小", "压缩比", "推理时间", "加速比", "参数量"]
    print_comparison_table(table_data, headers)

    # 分析蒸馏效果
    print("\n蒸馏效果分析：")
    vanilla_acc = results[1]['acc']
    kd_results = results[2:]

    if kd_results:
        best_kd = max(kd_results, key=lambda r: r['acc'])
        print(f"  独立训练精度: {vanilla_acc:.2f}%")
        print(f"  最佳蒸馏精度: {best_kd['acc']:.2f}%（{best_kd['name']}）")
        print(f"  最大蒸馏提升: {best_kd['acc'] - vanilla_acc:+.2f}%")
        print(f"  体积节省: 学生模型仅为教师的 {results[1]['size']/max(results[0]['size'], 0.01)*100:.1f}%")


def main():
    print("="*70)
    print("知识蒸馏方法汇总对比")
    print("="*70)

    results = run_distillation_comparison(num_epochs=10)
    print_comparison(results)


if __name__ == '__main__':
    main()
