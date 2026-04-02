"""
数据集加载工具
支持 CIFAR-10 数据集的自动下载和加载
"""

import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


def get_cifar10_transforms(augment=True):
    """
    获取 CIFAR-10 数据预处理变换

    参数：
        augment: 是否使用数据增强（训练集建议开启）

    返回：
        train_transform: 训练集变换
        test_transform: 测试集变换
    """
    # 测试集变换：仅归一化，不做随机变换
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        # CIFAR-10 各通道的均值和标准差（ImageNet 统计值近似）
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])

    if augment:
        # 训练集变换：随机裁剪、水平翻转 + 归一化
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),    # 随机裁剪，边缘填充4像素
            transforms.RandomHorizontalFlip(),        # 随机水平翻转
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.4914, 0.4822, 0.4465),
                std=(0.2470, 0.2435, 0.2616)
            )
        ])
    else:
        train_transform = test_transform

    return train_transform, test_transform


def get_cifar10_loaders(
    data_root='./data',
    batch_size=128,
    num_workers=2,
    augment=True,
    train_subset=None,
    test_subset=None
):
    """
    获取 CIFAR-10 数据加载器

    参数：
        data_root: 数据集存储路径
        batch_size: 批大小
        num_workers: 数据加载工作线程数
        augment: 训练集是否使用数据增强
        train_subset: 训练集子集大小（None 表示使用全部）
        test_subset: 测试集子集大小（None 表示使用全部）

    返回：
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
    """
    # 获取数据变换
    train_transform, test_transform = get_cifar10_transforms(augment)

    # 下载并加载训练集（download=True 会自动下载）
    train_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=train_transform
    )

    # 下载并加载测试集
    test_dataset = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=True,
        transform=test_transform
    )

    # 如果指定了子集大小，取前 N 个样本（加速实验）
    if train_subset is not None:
        train_dataset = Subset(train_dataset, range(min(train_subset, len(train_dataset))))
    if test_subset is not None:
        test_dataset = Subset(test_dataset, range(min(test_subset, len(test_dataset))))

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # 将数据放入固定内存，加速 GPU 数据传输
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


def get_calibration_loader(data_root='./data', batch_size=64, num_samples=1000):
    """
    获取静态量化的校准数据加载器
    校准数据用于统计激活值的分布，确定量化参数

    参数：
        data_root: 数据集存储路径
        batch_size: 批大小
        num_samples: 校准样本数量（不需要太多）

    返回：
        calibration_loader: 校准数据加载器
    """
    _, test_transform = get_cifar10_transforms(augment=False)

    # 使用训练集的一部分作为校准数据
    calib_dataset = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=True,
        transform=test_transform
    )

    # 取前 num_samples 个样本
    calib_dataset = Subset(calib_dataset, range(min(num_samples, len(calib_dataset))))

    calib_loader = DataLoader(
        calib_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    return calib_loader


# CIFAR-10 类别名称
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# CIFAR-10 类别对应的中文名称
CIFAR10_CLASSES_ZH = [
    '飞机', '汽车', '鸟', '猫', '鹿',
    '狗', '青蛙', '马', '船', '卡车'
]
