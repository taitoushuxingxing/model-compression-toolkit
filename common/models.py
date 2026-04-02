"""
基础模型定义
包含：
  - SimpleCNN: 简单卷积神经网络（轻量级，适合快速实验）
  - TeacherCNN: 较大的教师模型（适合知识蒸馏实验）
  - StudentCNN: 较小的学生模型
  - ResNetBlock: 残差块
  - SimpleResNet: 简单残差网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    简单卷积神经网络，用于 CIFAR-10 分类
    结构：2层卷积 + 3层全连接
    参数量约 0.9M
    """

    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        # 第一个卷积块：输入 3×32×32 → 32×16×16
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 第二个卷积块：32×16×16 → 64×8×8
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # 第三个卷积块：64×8×8 → 128×4×4
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(2, 2)

        # 全连接层：128×4×4 → 256 → 128 → num_classes
        self.fc1 = nn.Linear(128 * 4 * 4, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, num_classes)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # 第一个卷积块
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        # 第二个卷积块
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        # 第三个卷积块
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        # 展平
        x = x.view(x.size(0), -1)
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class TeacherCNN(nn.Module):
    """
    较大的教师模型，用于知识蒸馏
    结构：4层卷积 + 3层全连接
    参数量约 3.6M
    """

    def __init__(self, num_classes=10):
        super(TeacherCNN, self).__init__()

        # 卷积块 1：3×32×32 → 64×32×32
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # 卷积块 2：64×32×32 → 128×16×16
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 卷积块 3：128×16×16 → 256×16×16
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # 卷积块 4：256×16×16 → 256×8×8
        self.conv4 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool2 = nn.MaxPool2d(2, 2)

        # 全局平均池化：256×8×8 → 256×4×4
        self.pool3 = nn.MaxPool2d(2, 2)

        # 全连接层
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool1(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool2(F.relu(self.bn4(self.conv4(x))))
        x = self.pool3(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class StudentCNN(nn.Module):
    """
    较小的学生模型，用于知识蒸馏
    结构：2层卷积 + 2层全连接
    参数量约 0.35M（约为教师模型的 1/10）
    """

    def __init__(self, num_classes=10):
        super(StudentCNN, self).__init__()

        # 卷积块 1：3×32×32 → 32×16×16
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)

        # 卷积块 2：32×16×16 → 64×8×8
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)

        # 全连接层：64×8×8 → 128 → num_classes
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class ResNetBlock(nn.Module):
    """
    基础残差块（Basic Block）
    包含两个 3×3 卷积，带有跳跃连接（skip connection）
    """

    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()

        # 主路径：两个卷积层
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 跳跃连接：当输入输出维度不匹配时，使用 1×1 卷积调整
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        # 主路径
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # 加上跳跃连接（残差）
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class SimpleResNet(nn.Module):
    """
    简化版 ResNet，适用于 CIFAR-10
    参考 ResNet-20 的设计，但更简单
    """

    def __init__(self, num_classes=10, num_blocks_per_stage=2):
        super(SimpleResNet, self).__init__()

        # 初始卷积：3×32×32 → 16×32×32
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)

        # 三个阶段（stage）的残差块
        self.stage1 = self._make_stage(16, 16, num_blocks_per_stage, stride=1)   # 16×32×32
        self.stage2 = self._make_stage(16, 32, num_blocks_per_stage, stride=2)   # 32×16×16
        self.stage3 = self._make_stage(32, 64, num_blocks_per_stage, stride=2)   # 64×8×8

        # 全局平均池化 + 全连接分类头
        self.avgpool = nn.AdaptiveAvgPool2d(1)   # 64×1×1
        self.fc = nn.Linear(64, num_classes)

    def _make_stage(self, in_channels, out_channels, num_blocks, stride):
        """创建一个阶段的残差块序列"""
        layers = []
        # 第一个块处理步幅变化
        layers.append(ResNetBlock(in_channels, out_channels, stride=stride))
        # 后续块步幅为 1
        for _ in range(1, num_blocks):
            layers.append(ResNetBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


def get_model(model_name, num_classes=10):
    """
    根据名称获取模型

    参数：
        model_name: 模型名称，可选 'simple_cnn', 'teacher_cnn', 'student_cnn', 'resnet'
        num_classes: 分类数量

    返回：
        model: PyTorch 模型实例
    """
    models = {
        'simple_cnn': SimpleCNN,
        'teacher_cnn': TeacherCNN,
        'student_cnn': StudentCNN,
        'resnet': SimpleResNet,
    }
    if model_name not in models:
        raise ValueError(f"未知模型名称: {model_name}，可选: {list(models.keys())}")
    return models[model_name](num_classes=num_classes)
