# 颌下腺分割任务 - 项目分析计划 (Plan)

## 1. 数据情况分析

### 1.1 数据集概览

| 项目 | 详情 |
|------|------|
| 数据集名称 | Dataset001_XXY |
| 模态 | CT (单通道) |
| 训练样本数 | 64 |
| 文件格式 | .nii.gz |
| 图像读写器 | SimpleITKIO |

### 1.2 标签体系 (11类)

| 标签ID | 名称 | 说明 |
|--------|------|------|
| 0 | background | 背景 |
| 1 | stone | 颌下腺结石（核心分割目标） |
| 2 | bland | 颌下腺腺体 |
| 3 | lower_skull | 下颌骨 |
| 4 | upper_skull | 上颌骨 |
| 5 | upper_teeth | 上牙列 |
| 6 | lower_teeth | 下牙列 |
| 7 | left_ear | 左耳 |
| 8 | left_eye | 左眼 |
| 9 | right_ear | 右耳 |
| 10 | right_eye | 右眼 |

### 1.3 CT数据特征 (来自dataset_fingerprint.json)

| 指标 | 值 |
|------|-----|
| 强度范围 | -3024 ~ 3071 HU |
| 均值 | 1093.02 HU |
| 中位数 | 1110 HU |
| 标准差 | 572.59 HU |
| 0.5百分位 | 0 HU |
| 99.5百分位 | 2858 HU |

### 1.4 图像几何特征

- **原始间距 (spacing)**: z轴 1.25mm，面内约 0.32~0.48mm（各向异性）
- **中位数间距**: [1.25, 0.381, 0.381] mm
- **裁剪后中位数尺寸**: [121, 512, 512] voxels
- **裁剪后尺寸范围**: z轴 91~192, 面内固定 512×512

### 1.5 数据划分

- 采用 **5折交叉验证** (5-fold cross-validation)
- 训练集: 约51个样本/折 (80%)
- 验证集: 约13个样本/折 (20%)
- 划分种子: 12345（固定可复现）
- 划分文件: `nnUNet_preprocessed/Dataset001_XXY/splits_final.json`

### 1.6 预处理流水线

1. **裁剪 (Cropping)**: 去除背景区域，仅保留有意义的ROI
2. **重采样 (Resampling)**: 统一到目标间距 [1.25, 0.381, 0.381]
3. **归一化 (Normalization)**: CT特有的归一化方案（CTNormalization），基于前景体素统计

---

## 2. 模型架构分析

### 2.1 框架

- 基于 **nnU-Net v2** 框架
- 论文: Isensee et al., "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation", Nature Methods, 2021

### 2.2 3D Full Resolution U-Net 架构

```
网络类: PlainConvUNet (dynamic_network_architectures)
```

#### 编码器 (Encoder)

| Stage | 特征通道数 | 卷积核 | 步长 | 卷积层数 |
|-------|-----------|--------|------|---------|
| 1 | 32 | [1, 3, 3] | [1, 1, 1] | 2 |
| 2 | 64 | [3, 3, 3] | [1, 2, 2] | 2 |
| 3 | 128 | [3, 3, 3] | [2, 2, 2] | 2 |
| 4 | 256 | [3, 3, 3] | [2, 2, 2] | 2 |
| 5 | 320 | [3, 3, 3] | [2, 2, 2] | 2 |
| 6 | 320 | [3, 3, 3] | [1, 2, 2] | 2 |

#### 解码器 (Decoder)

- 5个解码阶段，每阶段2层卷积
- 跳跃连接 (skip connections) 连接编码器对应层
- 深层监督 (Deep Supervision): 在多个解码层输出计算辅助损失

#### 网络超参数汇总

| 参数 | 值 |
|------|-----|
| 总阶段数 | 6 (encoder) + 5 (decoder) |
| 最大通道数 | 320 |
| 卷积类型 | Conv3d |
| 归一化 | InstanceNorm3d (eps=1e-5, affine=True) |
| 激活函数 | LeakyReLU (inplace=True) |
| Dropout | 无 |
| 深层监督 | 启用 (5个输出尺度) |
| 输入通道 | 1 (CT) |
| 输出通道 | 11 (对应11个标签类) |

### 2.3 各向异性处理

- 由于数据具有各向异性（z轴间距远大于面内），第一层编码器使用各向异性卷积核 [1, 3, 3]
- 第一层解码器步长为 [1, 2, 2]，在z轴不进行下采样
- 这保持了z轴方向的分辨率，适合处理薄层结构

### 2.4 训练配置 (3d_fullres)

| 参数 | 值 |
|------|-----|
| Patch Size | [48, 192, 192] |
| Batch Size | 2 |
| 目标间距 | [1.25, 0.381, 0.381] |
| 优化器 | SGD (momentum=0.99, nesterov=True) |
| 初始学习率 | 1e-2 |
| 权重衰减 | 3e-5 |
| 学习率调度 | PolyLR (多项式衰减) |
| 总训练轮数 | 1000 |
| 每轮迭代次数 | 250 |
| 每轮验证迭代次数 | 50 |

### 2.5 损失函数

- **主损失**: Dice Loss + Cross Entropy Loss (DC_and_CE_loss)
  - Dice权重: 1.0
  - CE权重: 1.0
  - Dice平滑: 1e-5
  - 不使用背景Dice
- **深层监督权重**: 按分辨率指数衰减 [1/2, 1/4, 1/8, 1/16, 0]，归一化后和为1

### 2.6 数据增强

| 增强类型 | 概率 | 参数 |
|---------|------|------|
| 空间变换 (旋转+缩放) | 1.0 | 旋转±180°(面内), 缩放0.7~1.4 |
| 高斯噪声 | 0.1 | 方差0~0.1 |
| 高斯模糊 | 0.2 | sigma 0.5~1.0 |
| 亮度增强 | 0.15 | 乘数0.75~1.25 |
| 对比度增强 | 0.15 | 范围0.75~1.25 |
| 低分辨率模拟 | 0.25 | 缩放0.5~1.0 |
| Gamma校正 (含反转) | 0.1 | gamma 0.7~1.5 |
| Gamma校正 (不含反转) | 0.3 | gamma 0.7~1.5 |
| 镜像翻转 | 1.0 | 三轴均允许 |

---

## 3. 模型评估指标

### 3.1 训练期间评估 (在线评估)

在训练过程中，每个epoch结束后在验证集上计算：

- **Pseudo Dice Score** (逐类): 基于验证patch的累计TP/FP/FN计算
  - 公式: `Dice = 2*TP / (2*TP + FP + FN)`
- **Mean Foreground Dice**: 所有前景类Dice的平均值
- **训练损失**: DC+CE复合损失
- **验证损失**: DC+CE复合损失
- **EMA Dice**: 用于选择最佳检查点

### 3.2 最终评估指标 (离线评估)

训练完成后，在完整验证集上逐样本计算：

| 指标 | 说明 |
|------|------|
| Dice Score | 每类别的Dice系数 (2*TP/(2*TP+FP+FN)) |
| IoU (Jaccard) | 交并比 (TP/(TP+FP+FN)) |
| TP / FP / FN / TN | 像素级混淆矩阵 |
| n_pred / n_ref | 预测/参考前景像素数 |
| Foreground Mean | 所有前景类指标的平均值 |

### 3.3 当前训练状态

- **已训练Fold**: fold_0 (仅完成1折)
- **检查点**: `checkpoint_final.pth` (最终模型权重)
- **待完成**: fold_1 ~ fold_4 的训练
- **待完成**: 交叉验证结果汇总 (accumulate_cv_results)

---

## 4. 模型可解释性分析

### 4.1 现有可解释性方法

nnU-Net框架本身不内置可解释性工具（如Grad-CAM、Attention Map等），但可通过以下方式进行分析：

#### 4.1.1 分割结果可视化
- 将预测结果与GT标签叠加显示
- 逐类分析分割质量（Dice、IoU）
- 可视化每个类别的TP/FP/FN区域

#### 4.1.2 基于特征的下游分析
项目已构建了完整的结石特征提取与分析流水线：

- **几何特征**: 体积、表面积、等效直径、Feret直径、主轴长度、球形度、紧密度等
- **空间关系特征**: 结石与腺体的关系(inner/intersect/outer)、取出距离、表面距离
- **解剖位置特征**: 垂直距离、LR下颌连线距离、垂足位置
- **LightGBM难度预测**: 基于上述特征训练4分类难度预测模型

#### 4.1.3 网络结构可解释性
- nnU-Net的"自我配置"特性本身就是一种可解释性：架构选择完全由数据特征驱动
- 各向异性卷积核的选择反映了数据特性
- 深层监督权重分配反映了不同分辨率输出的重要性

### 4.2 建议补充的可解释性方法

1. **Grad-CAM / Grad-CAM++**: 对关键切片生成热力图，可视化模型关注的区域
2. **Occlusion Sensitivity**: 系统性遮挡分析，评估不同区域对分割结果的影响
3. **Feature Map Visualization**: 可视化编码器/解码器中间层特征图
4. **Uncertainty Estimation**: 通过蒙特卡洛Dropout或测试时增强评估预测不确定性
5. **SHAP/LIME**: 对LightGBM难度预测模型进行特征重要性分析

---

## 5. 项目文件结构

```
Oral-nnUNet/
├── nnUNet_raw/Dataset001_XXY/      # 原始数据
│   ├── imagesTr/                    # 训练图像 (64个 .nii.gz)
│   ├── labelsTr/                    # 训练标签 (64个 .nii.gz)
│   ├── imagesTest_output/           # 测试集输出
│   └── dataset.json                 # 数据集描述
├── nnUNet_preprocessed/Dataset001_XXY/  # 预处理数据
│   ├── dataset.json
│   ├── dataset_fingerprint.json     # 数据指纹
│   ├── nnUNetPlans.json             # 网络计划
│   └── splits_final.json            # 5折交叉验证划分
├── nnUNet_results/Dataset001_XXY/   # 训练结果
│   └── nnUNetTrainer__nnUNetPlans__3d_fullres/
│       └── fold_0/
│           └── checkpoint_final.pth  # 最终模型权重
├── nnunetv2/                        # nnU-Net v2 框架代码
├── LightGBM/                        # 结石难度预测模型
│   ├── data/processed/              # 处理后的特征数据
│   ├── scripts/                     # 训练/预处理脚本
│   └── src/                         # 源代码
├── scripts/                         # 分析脚本
│   ├── 结石综合特征.py              # 结石综合特征提取
│   ├── 结石几何特征.py              # 结石几何特征
│   ├── 结石取出距离.py              # 结石-腺体距离
│   ├── 结石质心垂直距离.py          # 质心垂直距离
│   ├── 结石质心下颌连线距离.py      # LR连线距离
│   ├── 清理腺体连通域.py            # 后处理：去除小连通域
│   └── 一键训练.py                  # 训练入口
├── test/
│   └── stone_features_combined.csv  # 结石综合特征数据
└── asset/                           # 临床数据
    ├── 病历号                        # 解剖标志点
    └── 难度评分                      # 结石难度评分
```