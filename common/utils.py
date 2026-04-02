"""
通用工具函数
包含：
  - 模型大小计算
  - 推理时间测量
  - 精度评估
  - 模型训练函数
  - 结果打印工具
"""

import os
import time
import copy
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm


def get_model_size_mb(model):
    """
    计算模型文件大小（MB）
    通过将模型保存到临时文件来获取精确大小

    参数：
        model: PyTorch 模型

    返回：
        size_mb: 模型大小（MB）
    """
    import tempfile
    # 将模型保存到临时文件
    with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
        tmp_path = f.name

    try:
        torch.save(model.state_dict(), tmp_path)
        size_bytes = os.path.getsize(tmp_path)
        size_mb = size_bytes / (1024 * 1024)  # 转换为 MB
    finally:
        os.unlink(tmp_path)  # 删除临时文件

    return size_mb


def count_parameters(model):
    """
    统计模型参数量

    参数：
        model: PyTorch 模型

    返回：
        total: 总参数量
        trainable: 可训练参数量
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_inference_time(model, input_size=(1, 3, 32, 32), device='cpu', num_runs=100, warmup=10):
    """
    测量模型推理时间

    参数：
        model: PyTorch 模型
        input_size: 输入张量形状
        device: 运行设备
        num_runs: 测量轮数
        warmup: 预热轮数（不计入统计）

    返回：
        avg_time_ms: 平均推理时间（毫秒）
    """
    model = model.to(device)
    model.eval()

    # 创建随机输入
    dummy_input = torch.randn(input_size).to(device)

    # 预热（消除冷启动影响）
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)

    # 正式测量
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            if device == 'cuda':
                # GPU 需要同步才能准确计时
                torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(dummy_input)
            if device == 'cuda':
                torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # 转换为毫秒

    avg_time_ms = np.mean(times)
    return avg_time_ms


def evaluate_model(model, test_loader, device='cpu', criterion=None):
    """
    评估模型精度

    参数：
        model: PyTorch 模型
        test_loader: 测试数据加载器
        device: 运行设备
        criterion: 损失函数（可选）

    返回：
        accuracy: 测试准确率（%）
        avg_loss: 平均损失（如果提供了 criterion）
    """
    model = model.to(device)
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            # 计算损失
            if criterion is not None:
                loss = criterion(outputs, labels)
                total_loss += loss.item() * inputs.size(0)

            # 计算准确率
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total
    avg_loss = total_loss / total if criterion is not None else None

    return accuracy, avg_loss


def train_one_epoch(model, train_loader, optimizer, criterion, device='cpu', scheduler=None):
    """
    训练一个 epoch

    参数：
        model: PyTorch 模型
        train_loader: 训练数据加载器
        optimizer: 优化器
        criterion: 损失函数
        device: 运行设备
        scheduler: 学习率调度器（可选）

    返回：
        avg_loss: 平均训练损失
        accuracy: 训练准确率（%）
    """
    model = model.to(device)
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        # 前向传播
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    if scheduler is not None:
        scheduler.step()

    avg_loss = total_loss / total
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def train_model(
    model,
    train_loader,
    test_loader,
    num_epochs=10,
    lr=0.01,
    device='cpu',
    verbose=True,
    save_path=None
):
    """
    完整训练流程

    参数：
        model: PyTorch 模型
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        num_epochs: 训练轮数
        lr: 初始学习率
        device: 运行设备
        verbose: 是否打印训练过程
        save_path: 模型保存路径（None 表示不保存）

    返回：
        model: 训练后的模型
        best_acc: 最优测试准确率
    """
    model = model.to(device)

    # 使用 SGD 优化器 + 动量 + 权重衰减
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=5e-4
    )

    # 余弦退火学习率调度
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_model_state = None

    for epoch in range(num_epochs):
        # 训练一个 epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device, scheduler
        )

        # 在测试集上评估
        test_acc, test_loss = evaluate_model(model, test_loader, device, criterion)

        # 保存最优模型
        if test_acc > best_acc:
            best_acc = test_acc
            best_model_state = copy.deepcopy(model.state_dict())

        if verbose:
            print(
                f"Epoch [{epoch+1:3d}/{num_epochs}] "
                f"训练损失: {train_loss:.4f} 训练精度: {train_acc:.2f}% | "
                f"测试损失: {test_loss:.4f} 测试精度: {test_acc:.2f}%"
            )

    # 恢复最优模型权重
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 保存模型
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save(model.state_dict(), save_path)
        if verbose:
            print(f"模型已保存到: {save_path}")

    return model, best_acc


def get_device():
    """
    自动检测并返回可用设备（GPU 优先，否则 CPU）

    返回：
        device: torch.device 对象
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("使用 CPU")
    return device


def print_model_info(model, model_name="模型"):
    """
    打印模型基本信息

    参数：
        model: PyTorch 模型
        model_name: 模型名称
    """
    total_params, trainable_params = count_parameters(model)
    size_mb = get_model_size_mb(model)
    print(f"\n{'='*50}")
    print(f"模型名称: {model_name}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"模型大小: {size_mb:.2f} MB")
    print(f"{'='*50}")


def print_comparison_table(results, headers=None):
    """
    使用 tabulate 打印对比表格

    参数：
        results: 列表，每个元素是一行数据（列表或元组）
        headers: 表头列表
    """
    try:
        from tabulate import tabulate
        print(tabulate(results, headers=headers or [], tablefmt='grid'))
    except ImportError:
        # 如果没有安装 tabulate，手动打印
        if headers:
            print(" | ".join(str(h) for h in headers))
            print("-" * 80)
        for row in results:
            print(" | ".join(str(x) for x in row))


def count_zero_weights(model):
    """
    统计模型中零权重的比例（用于剪枝后的稀疏性分析）

    参数：
        model: PyTorch 模型

    返回：
        sparsity: 零权重比例（0.0 ~ 1.0）
    """
    total_weights = 0
    zero_weights = 0

    for name, param in model.named_parameters():
        if 'weight' in name:
            total_weights += param.numel()
            zero_weights += (param.data == 0).sum().item()

    if total_weights == 0:
        return 0.0
    return zero_weights / total_weights
