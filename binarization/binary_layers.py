"""
二值化层实现
包含：
  - BinarySign: 带 STE 的 Sign 函数（核心操作）
  - BinaryLinear: 二值化全连接层
  - BinaryConv2d: 二值化卷积层（含可选缩放因子）

原理：
  前向传播：使用 Sign(W) 二值化权重进行计算
  反向传播：使用 STE（直通估计器）传递梯度
            即假装 Sign 函数的梯度为 1（在 |W| ≤ 1 范围内）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinarySignSTE(torch.autograd.Function):
    """
    带有 STE（Straight-Through Estimator）的 Sign 函数

    前向传播：b = Sign(x) = +1 (x >= 0) 或 -1 (x < 0)
    反向传播：近似梯度 = 1（当 |x| <= clip_threshold 时）
              截断梯度 = 0（当 |x| > clip_threshold 时）

    STE 原理（Bengio et al., 2013）：
    在反向传播时，将 Sign 函数替换为恒等函数（或截断函数），
    使梯度可以"直接通过"二值化操作传递到真实权重。

    真实权重（Real-valued weights）在 [-1, 1] 范围内保持精确数值，
    只在前向传播时被二值化为 +1/-1。
    """

    @staticmethod
    def forward(ctx, x, clip_threshold=1.0):
        """
        前向传播：Sign 函数

        参数：
            ctx: 自动求导上下文
            x: 输入张量（真实权重）
            clip_threshold: STE 截断阈值（|x| > threshold 时梯度为0）
        """
        # 保存输入用于反向传播
        ctx.save_for_backward(x)
        ctx.clip_threshold = clip_threshold

        # Sign 函数：x >= 0 → +1，x < 0 → -1
        # 使用 sign() 注意：0 → 0，我们需要 0 → +1
        binary = x.sign()
        binary[binary == 0] = 1  # 将 0 映射为 +1

        return binary

    @staticmethod
    def backward(ctx, grad_output):
        """
        反向传播：STE 近似梯度

        将梯度"直通"到真实权重：
        - 在 |x| <= clip_threshold 范围内：梯度 = grad_output（直接传递）
        - 在 |x| > clip_threshold 范围内：梯度 = 0（截断）

        这相当于使用 htanh（硬双曲正切）作为 Sign 的近似。
        """
        x, = ctx.saved_tensors
        clip_threshold = ctx.clip_threshold

        # 复制梯度
        grad_input = grad_output.clone()

        # 截断超出范围的梯度（STE 的关键操作）
        grad_input[x.abs() > clip_threshold] = 0

        return grad_input, None  # None 对应 clip_threshold 参数（不需要梯度）


# 全局实例化，方便使用
binary_sign = BinarySignSTE.apply


class BinaryLinear(nn.Module):
    """
    二值化全连接层

    特点：
    1. 维护全精度的"影子权重"（real_weight）用于梯度更新
    2. 前向传播时将权重二值化为 +1/-1
    3. 反向传播通过 STE 更新全精度权重
    4. 可选：XNOR-Net 风格的通道级缩放因子

    参数：
        in_features: 输入特征维度
        out_features: 输出特征维度
        bias: 是否使用偏置（通常不用，用 BN 代替）
        use_scaling: 是否使用 XNOR-Net 风格的缩放因子
    """

    def __init__(self, in_features, out_features, bias=True, use_scaling=False):
        super(BinaryLinear, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.use_scaling = use_scaling

        # 全精度权重（"影子权重"）：用于梯度更新
        # 使用普通 nn.Parameter，不是 binary weights
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        # 初始化权重（Glorot 均匀初始化）
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        """
        前向传播：使用二值化权重计算

        步骤：
        1. 将权重二值化（通过 STE，保留反向传播的梯度路径）
        2. 可选：计算缩放因子 α = ||W||₁ / n
        3. 执行线性变换
        """
        # 权重二值化（前向用 +1/-1，反向用 STE 近似梯度）
        binary_weight = binary_sign(self.weight)

        if self.use_scaling:
            # XNOR-Net 风格：计算每行（每个输出神经元）的 L1 缩放因子
            # α = ||W_row||₁ / in_features
            alpha = self.weight.abs().mean(dim=1, keepdim=True)  # [out, 1]
            # 缩放后的二值权重
            scaled_weight = binary_weight * alpha
            return F.linear(x, scaled_weight, self.bias)
        else:
            return F.linear(x, binary_weight, self.bias)

    def extra_repr(self):
        return (f'in_features={self.in_features}, '
                f'out_features={self.out_features}, '
                f'bias={self.bias is not None}, '
                f'use_scaling={self.use_scaling}')


class BinaryConv2d(nn.Module):
    """
    二值化卷积层

    特点：
    1. 权重维护为全精度，前向传播时临时二值化
    2. 支持通道级缩放因子（XNOR-Net 风格）
    3. 激活值可选择是否二值化（BNN vs BinaryConnect）

    参数：
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步幅
        padding: 填充
        bias: 是否使用偏置
        use_scaling: 是否使用输出通道级缩放因子
        binary_activation: 是否二值化激活值（True: 全二值化 BNN，False: 仅权重二值化）
    """

    def __init__(
        self,
        in_channels, out_channels, kernel_size=3,
        stride=1, padding=1, bias=False,
        use_scaling=True,
        binary_activation=False
    ):
        super(BinaryConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.use_scaling = use_scaling
        self.binary_activation = binary_activation

        # 全精度权重（影子权重）
        self.weight = nn.Parameter(
            torch.Tensor(out_channels, in_channels, *self.kernel_size)
        )
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        # 初始化：使用 Kaiming 均匀初始化（适合 ReLU/Sign 激活）
        nn.init.kaiming_uniform_(self.weight, a=0, mode='fan_in', nonlinearity='relu')

    def forward(self, x):
        """
        前向传播

        步骤：
        1. 可选：二值化激活值
        2. 对权重进行二值化（含 STE）
        3. 可选：计算缩放因子
        4. 执行卷积
        """
        # 可选：二值化激活值（BNN 风格）
        if self.binary_activation:
            x = binary_sign(x)

        # 权重二值化（使用 STE）
        binary_weight = binary_sign(self.weight)

        if self.use_scaling:
            # XNOR-Net 风格缩放因子：
            # 对每个输出通道（滤波器），计算其所有权重的 L1 均值
            # α[c] = ||W[c, :, :, :]||₁ / (C_in × kH × kW)
            alpha = self.weight.abs().mean(dim=[1, 2, 3], keepdim=True)  # [out, 1, 1, 1]
            binary_weight = binary_weight * alpha

        return F.conv2d(
            x, binary_weight, self.bias,
            stride=self.stride, padding=self.padding
        )

    def extra_repr(self):
        return (f'in_channels={self.in_channels}, '
                f'out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, '
                f'use_scaling={self.use_scaling}, '
                f'binary_activation={self.binary_activation}')


class BinaryActivation(nn.Module):
    """
    二值化激活层
    通常与 BatchNorm 配合使用：先 BN，再二值化激活

    用法：
        # 典型的二值化层序列
        nn.Sequential(
            BinaryConv2d(...),
            nn.BatchNorm2d(out_channels),
            BinaryActivation(),  # 对 BN 输出进行二值化
        )
    """

    def forward(self, x):
        return binary_sign(x)

    def extra_repr(self):
        return 'Sign(x) with STE backprop'


def count_binary_model_bits(model):
    """
    估算二值化模型的理论存储大小（比特）

    对于 BinaryConv2d 和 BinaryLinear 层，权重只需 1 bit 存储。
    其他层（BN、FC 分类头）仍然是全精度。

    参数：
        model: 包含二值化层的模型

    返回：
        binary_bits: 二值化层权重的总比特数
        fp32_bits: 全精度层权重的总比特数
        compression_ratio: 与全精度相比的压缩比
    """
    binary_bits = 0
    fp32_bits = 0

    for name, module in model.named_modules():
        if isinstance(module, (BinaryConv2d, BinaryLinear)):
            # 二值化层：每个权重只需 1 bit
            binary_bits += module.weight.numel() * 1
        elif isinstance(module, (nn.Conv2d, nn.Linear)):
            # 全精度层：每个权重 32 bits
            fp32_bits += module.weight.numel() * 32
            if module.bias is not None:
                fp32_bits += module.bias.numel() * 32

    total_fp32_if_no_binary = binary_bits * 32 + fp32_bits  # 如果都是 FP32
    total_actual = binary_bits + fp32_bits                   # 实际存储（混合精度）

    compression_ratio = total_fp32_if_no_binary / max(total_actual, 1)

    return binary_bits, fp32_bits, compression_ratio
