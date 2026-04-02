# 量化（Quantization）技术详解

## 一、什么是量化？

量化（Quantization）是将神经网络中的浮点数（通常是 FP32）转换为低比特整数（通常是 INT8）的过程。这样可以：
- **减小模型体积**：FP32 → INT8，体积缩小约 4 倍
- **加快推理速度**：整数运算比浮点运算更快（尤其在 CPU/NPU 上）
- **降低内存带宽**：减少数据传输量

## 二、量化原理

### 线性量化（Uniform Quantization）

```
量化：  q = round(r / S) + Z
反量化：r ≈ S × (q - Z)

参数：
  r = 原始浮点值
  q = 量化后整数值（如 INT8: -128 ~ 127）
  S = 缩放因子（Scale）
  Z = 零点偏移（Zero Point）
```

**对称量化**（Zero Point = 0）：
- 缩放因子 S = max(|r|) / 127
- 权重量化常用此方式

**非对称量化**（Zero Point ≠ 0）：
- 缩放因子 S = (max(r) - min(r)) / 255
- 激活值量化常用此方式（激活值通常非负）

## 三、量化方法分类

### 1. 训练后量化（PTQ, Post-Training Quantization）

训练完成后，直接对模型权重进行量化，无需重新训练。

```
原始 FP32 模型
    │
    ▼ 量化
INT8 模型（直接使用，或需要校准数据）
```

**动态量化**：
- 权重静态量化（提前量化好）
- 激活值在每次推理时动态量化
- 无需校准数据，适合 NLP 任务（LSTM/Transformer）
- PyTorch API: `torch.quantization.quantize_dynamic`

**静态量化**：
- 权重和激活值都预先量化
- 需要少量校准数据来统计激活值分布
- 推理效率更高（无需运行时量化激活值）
- 需要在模型中插入 `QuantStub` 和 `DeQuantStub`
- PyTorch API: `torch.quantization.prepare` + `torch.quantization.convert`

### 2. 量化感知训练（QAT, Quantization-Aware Training）

在训练时模拟量化误差（插入"伪量化"节点），让模型学会适应量化。

```
FP32 模型
    │ 插入 FakeQuantize 节点
    ▼
训练几个 epoch（模型学会适应量化误差）
    │ 转换
    ▼
INT8 量化模型（精度更高）
```

**优点**：精度损失最小，尤其对量化敏感的模型
**缺点**：需要额外的训练成本

## 四、量化粒度

| 粒度 | 说明 | 精度 | 复杂度 |
|---|---|---|---|
| 逐层（Per-tensor） | 整层使用一个 Scale/ZP | 较低 | 低 |
| 逐通道（Per-channel） | 每个卷积核通道独立 Scale/ZP | 较高 | 中 |
| 逐组（Per-group） | 权重分组，每组独立量化 | 高 | 高 |

## 五、代码说明

### post_training_quantization.py
- 实现动态量化（`torch.quantization.quantize_dynamic`）
- 实现静态量化（带校准过程）
- 对比 FP32 vs INT8 的精度、模型大小、推理速度

### quantization_aware_training.py
- 插入伪量化节点（FakeQuantize）
- 微调几个 epoch 适应量化误差
- 对比 QAT 前后精度

### compare.py
- 汇总所有量化方法的对比结果

## 六、运行方式

```bash
# 训练后量化（PTQ）
python quantization/post_training_quantization.py

# 量化感知训练（QAT）
python quantization/quantization_aware_training.py

# 汇总对比
python quantization/compare.py
```

## 七、预期输出示例

```
==============================
FP32 基准模型:
  精度: 75.23%
  模型大小: 3.58 MB
  推理时间: 52.3 ms

动态量化 (INT8):
  精度: 74.89%  (-0.34%)
  模型大小: 0.98 MB  (3.7x 压缩)
  推理时间: 31.2 ms  (1.7x 加速)

静态量化 (INT8):
  精度: 74.42%  (-0.81%)
  模型大小: 0.96 MB  (3.7x 压缩)
  推理时间: 26.8 ms  (1.9x 加速)

QAT (INT8):
  精度: 74.95%  (-0.28%)
  模型大小: 0.96 MB  (3.7x 压缩)
  推理时间: 26.5 ms  (1.9x 加速)
==============================
```

## 八、注意事项

1. **CPU 量化支持**：PyTorch 的量化主要针对 CPU 推理优化，GPU 上建议使用 FP16
2. **模型兼容性**：不是所有算子都支持量化，需要用 `QuantStub/DeQuantStub` 标记量化边界
3. **校准数据**：静态量化需要代表性的校准数据来统计激活值分布（通常 100-1000 个样本即可）
4. **精度影响因素**：量化位宽、量化粒度、校准数据质量都会影响精度
