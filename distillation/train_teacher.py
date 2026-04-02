"""
训练教师模型
训练一个较大的 CNN 作为知识蒸馏的教师模型，并保存权重

运行方式：
    python distillation/train_teacher.py
"""

import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.models import TeacherCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_model_info, count_parameters
)

# 教师模型保存路径
TEACHER_MODEL_PATH = './distillation/teacher_model.pth'


def main():
    """训练并保存教师模型"""
    print("="*60)
    print("训练教师模型（TeacherCNN）")
    print("="*60)

    device = get_device()

    # --------------------------------------------------------
    # 加载数据集
    # --------------------------------------------------------
    print("\n加载 CIFAR-10 数据集...")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=128,
        train_subset=10000,   # 使用 10000 个训练样本
        test_subset=2000      # 使用 2000 个测试样本
    )
    print(f"训练集大小: {len(train_loader.dataset)}")
    print(f"测试集大小: {len(test_loader.dataset)}")

    # --------------------------------------------------------
    # 定义教师模型
    # --------------------------------------------------------
    print("\n" + "-"*40)
    print("教师模型架构：TeacherCNN")
    print("  4 个卷积层（64, 128, 256, 256 通道）")
    print("  3 个全连接层（512, 256, 10）")
    print("-"*40)

    teacher_model = TeacherCNN(num_classes=10)
    print_model_info(teacher_model, "教师模型 TeacherCNN")

    # --------------------------------------------------------
    # 训练教师模型
    # --------------------------------------------------------
    print("\n开始训练教师模型...")
    print(f"训练设备: {device}")
    print("（教师模型较大，需要更多训练时间）")

    teacher_model, best_acc = train_model(
        teacher_model,
        train_loader,
        test_loader,
        num_epochs=10,   # 教师模型训练更多 epoch
        lr=0.01,
        device=device,
        verbose=True,
        save_path=TEACHER_MODEL_PATH
    )

    # --------------------------------------------------------
    # 评估教师模型
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("教师模型训练完成！")
    print("="*60)

    final_acc, _ = evaluate_model(teacher_model, test_loader, device)
    model_size = get_model_size_mb(teacher_model.to('cpu'))
    inf_time = measure_inference_time(teacher_model.to('cpu'), device='cpu')
    total_params, _ = count_parameters(teacher_model)

    print(f"\n教师模型性能指标：")
    print(f"  最优测试精度: {best_acc:.2f}%")
    print(f"  最终测试精度: {final_acc:.2f}%")
    print(f"  模型大小: {model_size:.2f} MB")
    print(f"  单张推理时间: {inf_time:.1f} ms")
    print(f"  参数量: {total_params:,}")
    print(f"\n教师模型已保存到: {TEACHER_MODEL_PATH}")
    print("请运行 python distillation/distill.py 进行知识蒸馏")


if __name__ == '__main__':
    main()
