"""
知识蒸馏训练学生模型
实现经典的 Hinton 知识蒸馏（输出层蒸馏）
对比：学生独立训练 vs 蒸馏训练 的精度差异

运行方式：
    python distillation/distill.py
    （确保已先运行 python distillation/train_teacher.py）
"""

import sys
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from common.dataset import get_cifar10_loaders
from common.models import TeacherCNN, StudentCNN
from common.utils import (
    get_device, train_model, evaluate_model,
    get_model_size_mb, measure_inference_time, print_comparison_table,
    count_parameters
)

# 教师模型权重路径
TEACHER_MODEL_PATH = './distillation/teacher_model.pth'


def distillation_loss(student_logits, teacher_logits, true_labels, temperature=4.0, alpha=0.3):
    """
    知识蒸馏损失函数（Hinton et al., 2015）

    总损失 = α × L_hard + (1-α) × T² × L_soft

    其中：
      L_hard: 学生输出与真实标签的交叉熵（学习"什么是对的"）
      L_soft: 学生软输出与教师软输出的 KL 散度（学习"教师怎么想的"）
      T: 温度参数，控制软标签的平滑程度
      α: 硬/软标签损失的平衡系数

    参数：
        student_logits: 学生模型的原始输出（未经 softmax），shape [batch, num_classes]
        teacher_logits: 教师模型的原始输出，shape [batch, num_classes]
        true_labels: 真实类别标签，shape [batch]
        temperature: 温度参数 T（通常 2~20，越大类间关系越丰富）
        alpha: 硬标签损失的权重（越小越重视软标签知识）

    返回：
        loss: 总蒸馏损失
        hard_loss: 硬标签损失
        soft_loss: 软标签损失
    """
    # 1. 硬标签损失：学生输出与真实标签的交叉熵
    hard_loss = F.cross_entropy(student_logits, true_labels)

    # 2. 软标签损失：KL 散度
    # 将 logits 除以温度 T，得到软化的概率分布
    # temperature softmax：T 越大，分布越平滑
    student_soft = F.log_softmax(student_logits / temperature, dim=1)
    teacher_soft = F.softmax(teacher_logits / temperature, dim=1)

    # KL 散度：KL(student || teacher) = Σ teacher_i * log(teacher_i / student_i)
    # PyTorch 的 kl_div 需要 log-probabilities 作为输入
    # reduction='batchmean' 表示对 batch 取平均
    soft_loss = F.kl_div(
        student_soft,
        teacher_soft,
        reduction='batchmean'
    )

    # 3. 合并损失
    # T² 系数：补偿高温时梯度的缩放（Hinton 论文中的推导）
    total_loss = alpha * hard_loss + (1 - alpha) * (temperature ** 2) * soft_loss

    return total_loss, hard_loss, soft_loss


def train_with_distillation(
    student_model,
    teacher_model,
    train_loader,
    test_loader,
    num_epochs=10,
    lr=0.01,
    temperature=4.0,
    alpha=0.3,
    device='cpu'
):
    """
    使用知识蒸馏训练学生模型

    蒸馏训练策略：
    1. 教师模型固定（不更新权重），只做前向传播
    2. 学生模型通过蒸馏损失更新权重
    3. 蒸馏损失 = α × 硬标签损失 + (1-α) × T² × 软标签损失

    参数：
        student_model: 学生模型（待训练）
        teacher_model: 教师模型（固定，不训练）
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        num_epochs: 训练轮数
        lr: 初始学习率
        temperature: 温度参数
        alpha: 硬标签权重
        device: 运行设备

    返回：
        student_model: 训练好的学生模型
        best_acc: 最优测试精度
    """
    print(f"\n蒸馏训练参数：")
    print(f"  温度 T = {temperature}（控制软标签平滑程度）")
    print(f"  α = {alpha}（硬标签权重，{alpha*100:.0f}% 硬 + {(1-alpha)*100:.0f}% 软）")
    print(f"  学习率 = {lr}")
    print(f"  训练 epoch = {num_epochs}")

    # 教师模型设为评估模式，冻结参数
    teacher_model = teacher_model.to(device)
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False

    student_model = student_model.to(device)
    optimizer = torch.optim.SGD(
        student_model.parameters(),
        lr=lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    best_acc = 0.0
    best_state = None

    for epoch in range(num_epochs):
        student_model.train()
        total_loss = 0.0
        total_hard = 0.0
        total_soft = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 教师模型前向传播（不计算梯度，节省内存）
            with torch.no_grad():
                teacher_logits = teacher_model(inputs)

            # 学生模型前向传播
            optimizer.zero_grad()
            student_logits = student_model(inputs)

            # 计算蒸馏损失
            loss, hard_loss, soft_loss = distillation_loss(
                student_logits, teacher_logits, labels, temperature, alpha
            )

            # 反向传播
            loss.backward()
            optimizer.step()

            # 统计
            total_loss += loss.item() * inputs.size(0)
            total_hard += hard_loss.item() * inputs.size(0)
            total_soft += soft_loss.item() * inputs.size(0)
            _, predicted = student_logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        scheduler.step()

        # 在测试集上评估
        student_model.eval()
        test_acc, _ = evaluate_model(student_model, test_loader, device)

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = copy.deepcopy(student_model.state_dict())

        train_acc = 100.0 * correct / total
        avg_loss = total_loss / total

        if (epoch + 1) % 2 == 0 or epoch == 0:
            print(f"  Epoch [{epoch+1:3d}/{num_epochs}] "
                  f"总损失: {avg_loss:.4f} "
                  f"训练精度: {train_acc:.2f}% | "
                  f"测试精度: {test_acc:.2f}%")

    if best_state:
        student_model.load_state_dict(best_state)

    return student_model, best_acc


def load_teacher_model(model_path, device):
    """
    加载教师模型权重

    参数：
        model_path: 权重文件路径
        device: 运行设备

    返回：
        teacher_model: 加载好的教师模型
    """
    teacher_model = TeacherCNN(num_classes=10)

    if os.path.exists(model_path):
        print(f"从 {model_path} 加载教师模型权重...")
        state_dict = torch.load(model_path, map_location=device)
        teacher_model.load_state_dict(state_dict)
        print("教师模型权重加载成功！")
    else:
        print(f"未找到教师模型权重文件 {model_path}")
        print("将重新训练教师模型（这可能需要一些时间）...")

        # 临时训练教师模型
        from common.utils import train_model as _train_model
        from common.dataset import get_cifar10_loaders as _get_loaders
        train_loader, test_loader = _get_loaders(
            batch_size=128, train_subset=10000, test_subset=2000
        )
        teacher_model, teacher_acc = _train_model(
            teacher_model, train_loader, test_loader,
            num_epochs=10, lr=0.01, device=device,
            verbose=False, save_path=model_path
        )
        print(f"教师模型训练完成，精度: {teacher_acc:.2f}%")

    return teacher_model.to(device)


def main():
    """主函数：演示知识蒸馏完整流程"""
    print("="*60)
    print("知识蒸馏（Knowledge Distillation）示例")
    print("="*60)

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

    # --------------------------------------------------------
    # 第一步：加载教师模型
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第一步：加载/训练教师模型")
    print("="*60)

    teacher_model = load_teacher_model(TEACHER_MODEL_PATH, device)
    teacher_acc, _ = evaluate_model(teacher_model, test_loader, device)
    teacher_size = get_model_size_mb(teacher_model.to('cpu'))
    teacher_time = measure_inference_time(teacher_model.to('cpu'), device='cpu')
    teacher_params, _ = count_parameters(teacher_model)

    print(f"\n教师模型（TeacherCNN）：")
    print(f"  精度: {teacher_acc:.2f}%")
    print(f"  大小: {teacher_size:.2f} MB")
    print(f"  推理时间: {teacher_time:.1f} ms")
    print(f"  参数量: {teacher_params:,}")

    # --------------------------------------------------------
    # 第二步：训练独立学生模型（不使用蒸馏，作为对比基准）
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第二步：独立训练学生模型（不使用蒸馏）")
    print("  这是蒸馏的对比基准")
    print("="*60)

    student_baseline = StudentCNN(num_classes=10)
    student_baseline, baseline_acc = train_model(
        student_baseline, train_loader, test_loader,
        num_epochs=10, lr=0.01, device=device
    )
    student_params, _ = count_parameters(student_baseline)
    student_size = get_model_size_mb(student_baseline.to('cpu'))
    student_time = measure_inference_time(student_baseline.to('cpu'), device='cpu')

    print(f"\n学生模型（StudentCNN，独立训练）：")
    print(f"  精度: {baseline_acc:.2f}%")
    print(f"  大小: {student_size:.2f} MB")
    print(f"  推理时间: {student_time:.1f} ms")
    print(f"  参数量: {student_params:,}")

    # --------------------------------------------------------
    # 第三步：蒸馏训练学生模型
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第三步：蒸馏训练学生模型（使用教师软标签）")
    print("="*60)

    student_distilled = StudentCNN(num_classes=10)
    student_distilled, distill_acc = train_with_distillation(
        student_distilled,
        teacher_model,
        train_loader,
        test_loader,
        num_epochs=10,
        lr=0.01,
        temperature=4.0,    # 温度参数
        alpha=0.3,           # 硬标签权重
        device=device
    )

    distill_size = get_model_size_mb(student_distilled.to('cpu'))
    distill_time = measure_inference_time(student_distilled.to('cpu'), device='cpu')

    print(f"\n学生模型（StudentCNN，蒸馏训练）：")
    print(f"  精度: {distill_acc:.2f}%")
    print(f"  大小: {distill_size:.2f} MB")
    print(f"  推理时间: {distill_time:.1f} ms")

    # 保存蒸馏模型
    distill_path = './distillation/student_distilled.pth'
    torch.save(student_distilled.state_dict(), distill_path)
    print(f"  蒸馏模型已保存: {distill_path}")

    # --------------------------------------------------------
    # 第四步：对比结果
    # --------------------------------------------------------
    print("\n" + "="*60)
    print("第四步：性能对比")
    print("="*60)

    results = [
        ["教师模型 (TeacherCNN)",
         f"{teacher_acc:.2f}%", "基准",
         f"{teacher_size:.2f} MB", "1×",
         f"{teacher_time:.1f} ms", "1×",
         f"{teacher_params:,}"],
        ["学生独立训练 (StudentCNN)",
         f"{baseline_acc:.2f}%", f"{baseline_acc - teacher_acc:+.2f}%",
         f"{student_size:.2f} MB", f"{teacher_size/max(student_size, 0.01):.1f}×",
         f"{student_time:.1f} ms", f"{teacher_time/max(student_time, 0.001):.1f}×",
         f"{student_params:,}"],
        ["学生蒸馏训练 (StudentCNN+KD)",
         f"{distill_acc:.2f}%", f"{distill_acc - teacher_acc:+.2f}%",
         f"{distill_size:.2f} MB", f"{teacher_size/max(distill_size, 0.01):.1f}×",
         f"{distill_time:.1f} ms", f"{teacher_time/max(distill_time, 0.001):.1f}×",
         f"{student_params:,}"],
    ]

    headers = ["模型", "精度", "vs教师", "大小", "压缩比", "推理时间", "加速比", "参数量"]
    print("\n知识蒸馏效果对比：")
    print_comparison_table(results, headers)

    print(f"\n蒸馏效果总结：")
    print(f"  学生独立训练精度: {baseline_acc:.2f}%")
    print(f"  学生蒸馏训练精度: {distill_acc:.2f}%")
    print(f"  蒸馏带来的提升:  {distill_acc - baseline_acc:+.2f}%")
    print(f"  体积优势: 学生模型仅为教师模型的 {student_size/teacher_size*100:.1f}%")


if __name__ == '__main__':
    main()
