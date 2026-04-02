# 模型压缩技术实战工具包

> 一个涵盖**量化（Quantization）、剪枝（Pruning）、知识蒸馏（Knowledge Distillation）和二值化（Binarization）**四大核心技术的 PyTorch 实战教程项目。

---

## 项目简介

本项目旨在提供一套完整、可运行的模型压缩技术实战代码，帮助开发者快速理解和应用主流的深度学习模型压缩方法。所有代码基于 **PyTorch** 框架，使用 **CIFAR-10** 数据集，包含详尽的中文注释，可在普通 CPU 上运行。

---

## 技术原理概述

### 1. 量化（Quantization）
将模型权重和激活值从高精度（FP32）转换为低精度（INT8 等）表示。核心公式：`q = round(r / S) + Z`，其中 S 为缩放因子，Z 为零点偏移。分为训练后量化（PTQ）和量化感知训练（QAT）两大类。PTQ 无需重新训练，简单快速；QAT 在训练中模拟量化误差，精度保持更好。量化可将模型体积缩减 2-4 倍，推理速度显著提升。

### 2. 剪枝（Pruning）
移除模型中"不重要"的参数，使模型变得稀疏。非结构化剪枝移除单个权重（基于 L1 幅值），产生稀疏矩阵；结构化剪枝移除整个通道/滤波器，可直接减小模型体积。剪枝通常配合微调使用，可将参数量减少 50%-90%。彩票假设（Lottery Ticket Hypothesis）表明稀疏子网络可以从头训练达到原始性能。

### 3. 知识蒸馏（Knowledge Distillation）
用大型教师模型指导训练小型学生模型。蒸馏损失：`L = α·L_hard + (1-α)·T²·KL_Div(student_soft, teacher_soft)`，其中 T 为温度参数，控制软标签的平滑程度。温度越高，软标签包含的"暗知识"越丰富，学生模型学到的类间关系越多。蒸馏使学生模型以更小体积获得接近教师的性能，如 DistilBERT 保留 BERT 97% 的性能，速度提升 60%。

### 4. 二值化（Binarization）
量化的极端形式（1-bit），将权重限制为 +1 和 -1。使用 Sign 函数二值化，通过 STE（Straight-Through Estimator）解决梯度消失问题：前向传播用二值权重，反向传播近似梯度为 1。二值化可将存储压缩 32 倍，用 XNOR+popcount 替代浮点乘法，实现极速推理。XNOR-Net 引入通道级缩放因子显著提升精度。

---

## 项目结构

```
model-compression-toolkit/
├── README.md                          # 项目总览（中文）
├── requirements.txt                   # 依赖文件
├── common/
│   ├── __init__.py
│   ├── dataset.py                     # 数据集加载工具（CIFAR-10）
│   ├── models.py                      # 基础模型定义（CNN、ResNet等）
│   └── utils.py                       # 工具函数（模型大小、推理时间、精度评估）
├── quantization/
│   ├── __init__.py
│   ├── README.md                      # 量化技术详细说明
│   ├── post_training_quantization.py  # 训练后量化（PTQ）
│   ├── quantization_aware_training.py # 量化感知训练（QAT）
│   └── compare.py                     # 量化方法汇总对比
├── pruning/
│   ├── __init__.py
│   ├── README.md                      # 剪枝技术详细说明
│   ├── unstructured_pruning.py        # 非结构化剪枝（L1幅值）
│   ├── structured_pruning.py          # 结构化剪枝（通道剪枝）
│   └── compare.py                     # 剪枝方法汇总对比
├── distillation/
│   ├── __init__.py
│   ├── README.md                      # 知识蒸馏详细说明
│   ├── train_teacher.py               # 训练教师模型
│   ├── distill.py                     # 知识蒸馏训练学生模型
│   └── compare.py                     # 蒸馏效果汇总对比
├── binarization/
│   ├── __init__.py
│   ├── README.md                      # 二值化详细说明
│   ├── binary_layers.py               # 二值化层（BinaryLinear、BinaryConv2d）
│   ├── binary_net.py                  # 二值化网络定义与训练
│   └── compare.py                     # 二值化效果汇总对比
└── examples/
    └── full_pipeline.py               # 完整流水线：蒸馏→剪枝→量化
```

---

## 环境安装

```bash
pip install -r requirements.txt
```

**依赖版本要求：**
- Python >= 3.7
- PyTorch >= 1.9.0
- torchvision >= 0.10.0

---

## 快速开始

### 量化（Quantization）

```bash
# 训练后量化（PTQ）：对比 FP32 vs 动态量化 vs 静态量化
python quantization/post_training_quantization.py

# 量化感知训练（QAT）
python quantization/quantization_aware_training.py

# 汇总对比所有量化方法
python quantization/compare.py
```

### 剪枝（Pruning）

```bash
# 非结构化剪枝（L1幅值，多稀疏率对比）
python pruning/unstructured_pruning.py

# 结构化通道剪枝（实际减小模型）
python pruning/structured_pruning.py

# 汇总对比
python pruning/compare.py
```

### 知识蒸馏（Knowledge Distillation）

```bash
# 第一步：训练教师模型并保存权重
python distillation/train_teacher.py

# 第二步：蒸馏训练学生模型
python distillation/distill.py

# 汇总对比教师/学生/蒸馏结果
python distillation/compare.py
```

### 二值化（Binarization）

```bash
# 训练二值化网络并与全精度对比
python binarization/binary_net.py

# 汇总对比
python binarization/compare.py
```

### 完整流水线

```bash
# 演示 蒸馏 → 剪枝 → 量化 的完整流程
python examples/full_pipeline.py
```

---

## 效果对比（预期示例）

| 方法 | 精度（%） | 模型大小（MB） | 推理时间（ms） | 压缩比 |
|---|---|---|---|---|
| FP32 基准模型 | 75.0 | 3.6 | 50 | 1× |
| 动态量化（INT8） | 74.5 | 0.95 | 30 | ~4× |
| 静态量化（INT8） | 74.2 | 0.95 | 25 | ~4× |
| QAT（INT8） | 74.8 | 0.95 | 25 | ~4× |
| 非结构化剪枝（50%） | 73.8 | 3.6* | 48 | - |
| 结构化通道剪枝（50%） | 72.5 | 1.8 | 28 | ~2× |
| 知识蒸馏（学生模型） | 71.0 | 0.9 | 15 | ~4× |
| 二值化网络 | 65.0 | 0.11 | 10 | ~32× |
| 蒸馏→剪枝→量化 | 70.0 | 0.25 | 8 | ~14× |

> *非结构化剪枝需要专用稀疏计算库才能实际加速推理

---

## 各模块详细说明

- [量化模块 README](quantization/README.md)
- [剪枝模块 README](pruning/README.md)
- [知识蒸馏模块 README](distillation/README.md)
- [二值化模块 README](binarization/README.md)

---

## 参考文献

1. **量化**: Guo, Y. et al. "A Survey of FPGA-Based Neural Network Accelerator." *arXiv* 2017.
2. **PTQ**: Nagel, M. et al. "Data-Free Quantization Through Weight Equalization and Bias Correction." *ICCV* 2019.
3. **QAT**: Jacob, B. et al. "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference." *CVPR* 2018.
4. **剪枝**: Han, S. et al. "Learning both Weights and Connections for Efficient Neural Networks." *NeurIPS* 2015.
5. **通道剪枝**: Liu, Z. et al. "Learning Efficient Convolutional Networks through Network Slimming." *ICCV* 2017.
6. **彩票假设**: Frankle, J. & Carlin, M. "The Lottery Ticket Hypothesis." *ICLR* 2019.
7. **知识蒸馏**: Hinton, G. et al. "Distilling the Knowledge in a Neural Network." *NeurIPS Workshop* 2015.
8. **BNN**: Hubara, I. et al. "Binarized Neural Networks." *NeurIPS* 2016.
9. **XNOR-Net**: Rastegari, M. et al. "XNOR-Net: ImageNet Classification Using Binary Convolutional Neural Networks." *ECCV* 2016.
10. **Bi-Real Net**: Liu, Z. et al. "Bi-Real Net: Enhancing the Performance of 1-bit CNNs." *ECCV* 2018.