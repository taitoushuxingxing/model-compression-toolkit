# 二值化（Binarization）技术详解

## 一、什么是二值化？

二值化是量化的极端形式（1-bit 量化），将神经网络的**权重**（甚至**激活值**）限制为只有两个值：**+1 和 -1**。

## 二、为什么二值化极其高效？

```
传统卷积：   浮点乘法 + 浮点加法    → 每次运算需要数十个时钟周期
二值化卷积： XNOR 运算 + popcount  → 1 个时钟周期

存储节省：FP32（32位）→ 1-bit → 压缩比高达 32×
速度提升：XNOR 比浮点乘法快约 58×（理论值）
```

### 二值矩阵乘法 = XNOR + popcount

```
普通点积：c = Σ a_i × b_i
二值点积：c = popcount(XNOR(A_packed, B_packed)) × 2 - n

其中 popcount 统计 1 的个数（即同符号的数量）
```

## 三、二值化方法

### 符号函数（Sign Function）

```
b = Sign(x) = {+1, if x ≥ 0
               {-1, if x < 0
```

最简单的二值化方法，但信息损失大。

### 带缩放因子的二值化（XNOR-Net）

```
W ≈ α × B
其中 B = Sign(W)，α = ||W||₁ / n（L1 范数均值）
```

引入通道级缩放因子 α，显著减少量化误差，提升精度。

## 四、STE（Straight-Through Estimator）

二值化的最大挑战：Sign 函数的梯度几乎处处为零！

```python
# Sign 函数的真实导数
d_Sign(x)/dx = 0  (除 x=0 外处处为 0)
```

**解决方案：STE（直通估计器）**

Bengio et al. (2013) 提出：在反向传播时，假装 Sign 函数是恒等函数：

```python
# 前向传播：使用二值化权重
output = conv(binary_weight, input)

# 反向传播：梯度"直接通过"
∂L/∂W_real = ∂L/∂W_binary * 1  （在 |W_real| ≤ 1 范围内）
            = 0                  （在 |W_real| > 1 范围内）
```

用 PyTorch 实现：

```python
class BinarySign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.sign()  # +1 或 -1

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        # STE：只在 |x| ≤ 1 时传递梯度
        grad_input = grad_output.clone()
        grad_input[x.abs() > 1] = 0  # 截断超出范围的梯度
        return grad_input
```

## 五、经典二值化模型

| 模型 | 特点 | 精度（ImageNet Top-1） |
|---|---|---|
| BinaryConnect | 仅二值化权重，激活保留 FP | 比 FP 低约 2-3% |
| BNN | 权重+激活都二值化 | 约 42.2% |
| XNOR-Net | 带缩放因子的权重+激活二值化 | 约 44.2% |
| Bi-Real Net | 实值短路连接 | 约 56.4% |
| ReActNet | 可学习的分布重塑 | 约 69.4% |
| BitNet | 1-bit LLM Transformer | 接近 FP16 |

## 六、代码说明

### binary_layers.py
- `BinarySign`: 自定义 Sign 函数（带 STE 反向传播）
- `BinaryLinear`: 二值化全连接层
- `BinaryConv2d`: 二值化卷积层
- 可选实现缩放因子（XNOR-Net 风格）

### binary_net.py
- 使用二值化层构建网络
- 训练二值化网络
- 对比全精度 vs 二值化的精度和大小

### compare.py
- 汇总对比结果

## 七、运行方式

```bash
# 训练二值化网络并与全精度对比
python binarization/binary_net.py

# 汇总对比
python binarization/compare.py
```

## 八、预期输出示例

```
=====================================
二值化网络效果对比：
+-------------------+--------+----------+
| 模型              | 精度   | 大小(MB) |
+===================+========+==========+
| 全精度 CNN        | 75.2%  | 3.58 MB  |
| 仅权重二值化      | 70.1%  | 0.12 MB  |
| 权重+激活二值化   | 64.8%  | 0.12 MB  |
| XNOR风格（带α）  | 71.5%  | 0.12 MB  |
+-------------------+--------+----------+
```

## 九、注意事项

1. **首尾层不二值化**：第一层（输入层）和最后一层（分类头）通常保留全精度
2. **BN 层很重要**：每个二值化层后通常加 BatchNorm，防止梯度消失
3. **训练不稳定**：二值化网络训练比普通网络更不稳定，需要：
   - 较小的学习率
   - 更多的 epoch
   - 维护全精度的"影子权重"用于梯度更新
4. **理论 vs 实践**：理论上 32× 压缩，实际存储节省取决于框架支持
