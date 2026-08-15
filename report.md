# 颌下腺结石分割任务 - 详细分析报告

---

## 摘要

本报告对颌下腺（Submandibular Gland）结石CT图像分割项目进行了全面的技术分析。项目基于nnU-Net v2框架，使用64例CT数据训练了一个3D全分辨率U-Net模型，实现对颌下腺结石及相关解剖结构（共11类）的自动分割。在此基础上，项目还构建了结石几何特征提取与难度预测（LightGBM）的完整下游分析流水线。

---

## 1. 项目背景与目标

### 1.1 临床背景

颌下腺结石（Sialolithiasis）是涎腺疾病中最常见的类型，约占涎腺结石的80%-90%。CT是诊断颌下腺结石的重要影像学手段。精确的结石分割对于：

- 结石体积/形态定量评估
- 手术难度预判
- 手术路径规划
- 治疗决策支持

具有重要意义。

### 1.2 项目目标

1. **多类解剖结构分割**: 同时分割结石、腺体、上下颌骨、牙列、耳、眼等11类结构
2. **结石特征提取**: 基于分割结果自动提取结石的几何与空间关系特征
3. **难度预测**: 利用提取的特征训练LightGBM模型预测结石取出难度（1-4级）

---

## 2. 数据详细分析

### 2.1 数据集规模与构成

| 属性 | 值 |
|------|-----|
| 数据集名称 | Dataset001_XXY |
| 模态 | CT (单通道, 非增强) |
| 训练样本数 | 64 |
| 测试样本数 | 待确认 |
| 输入格式 | .nii.gz (NIfTI压缩格式) |
| 标签格式 | .nii.gz (整数标签) |

### 2.2 标签体系设计

标签体系设计为多类分割，覆盖了颌面部关键解剖结构：

| ID | 名称 | 临床意义 |
|----|------|---------|
| 0 | background | 背景 |
| 1 | stone | **核心目标**: 颌下腺结石 |
| 2 | bland | 颌下腺腺体（结石所在位置） |
| 3 | lower_skull | 下颌骨（半侧） |
| 4 | upper_skull | 上颌骨（半侧） |
| 5 | upper_teeth | 上牙列 |
| 6 | lower_teeth | 下牙列 |
| 7 | left_ear | 左耳 |
| 8 | left_eye | 左眼 |
| 9 | right_ear | 右耳 |
| 10 | right_eye | 右眼 |

**设计评析**: 该标签体系设计合理，将颌面部主要结构纳入分割范围。多类分割相比单一结石分割有以下优势：
- 提供解剖上下文信息，有助于模型学习空间关系
- 同时输出多个结构，可用于后续的多任务分析
- 骨骼和软组织类别同时存在，增加了任务的复杂性

### 2.3 CT强度分布分析

基于nnU-Net自动提取的dataset_fingerprint：

```
CT强度统计 (前景区域):
  min:        -3024 HU
  max:         3071 HU
  mean:       1093.0 HU
  median:     1110.0 HU
  std:         572.6 HU
  P0.5:          0.0 HU
  P99.5:      2858.0 HU
```

**分析**:
- 强度范围覆盖了典型的CT HU值范围（空气约-1000 HU，骨骼约+1000-3000 HU）
- 均值1093 HU表明前景区域以骨骼和软组织混合为主
- 标准差572.6 HU说明组织对比度适中
- 0.5和99.5百分位（0~2858 HU）用于CT归一化，有效去除了极值的影响

### 2.4 图像几何特性

**空间分辨率**:
- 64个样本的z轴间距统一为1.25mm（说明CT扫描协议一致）
- 面内间距范围为0.318~0.483mm，中位数0.381mm
- 各向异性比: 1.25 / 0.381 ≈ 3.28，属于中等程度的各向异性

**图像尺寸** (裁剪后):
- z轴范围: 91~192 slices (中位数121)
- 面内: 固定512×512
- 表明不同患者的颌面部扫描范围存在差异（z轴范围差异约2倍）

**nnU-Net对各向异性的处理**:
- 被识别为各向异性数据（z轴间距/面内间距 > ANISO_THRESHOLD）
- 自动采用dummy 2D数据增强策略
- 第一层使用各向异性卷积核 [1, 3, 3]（z轴不卷积）
- 前两层在z轴不进行下采样

### 2.5 数据划分策略

采用5折交叉验证（stratified 5-fold CV）:
- 种子固定为12345，确保可复现
- 每折约51训练 + 13验证
- 80:20的训练/验证比例

**优缺点分析**:
- 优点: 充分利用有限数据，每个样本都有机会被验证
- 缺点: 64个样本的5折CV，每折验证集仅13例，统计波动可能较大

### 2.6 预处理流程分析

```
原始CT数据
    ↓
[1] Cropping: 基于前景mask裁剪背景区域
    ↓
[2] Resampling: 重采样到目标间距 [1.25, 0.381, 0.381] mm
    ↓
[3] CTNormalization: 基于P0.5-P99.5百分位进行clip + z-score归一化
    ↓
预处理后的数据 (用于训练)
```

**CTNormalization详解**:
- Clip到 [0, 2858] HU 范围
- 减去均值，除以标准差进行z-score归一化
- 仅对前景区域（非零标签）进行统计

---

## 3. 模型架构深入分析

### 3.1 框架选择依据

选择nnU-Net v2作为基础框架的合理性：
1. **自配置**: 无需手动调参，框架自动根据数据特性配置网络
2. **医学影像优化**: 专门针对医学影像分割设计，经过大量验证
3. **可复现**: 固定随机种子，所有配置参数可追溯
4. **Nature Methods发表**: 经同行评审的成熟方法

### 3.2 PlainConvUNet 3D Full Resolution

模型采用经典的编码器-解码器U-Net架构：

```
输入: [1, 48, 192, 192] (batch=2)
    ↓
[Encoder Stage 1] Conv[1,3,3]×2 + IN + LReLU → 32ch, 保持尺寸
    ↓
[Encoder Stage 2] Conv[3,3,3]×2 + IN + LReLU → 64ch, [1,2,2]下采样
    ↓
[Encoder Stage 3] Conv[3,3,3]×2 + IN + LReLU → 128ch, [2,2,2]下采样
    ↓
[Encoder Stage 4] Conv[3,3,3]×2 + IN + LReLU → 256ch, [2,2,2]下采样
    ↓
[Encoder Stage 5] Conv[3,3,3]×2 + IN + LReLU → 320ch, [2,2,2]下采样
    ↓
[Encoder Stage 6] Conv[3,3,3]×2 + IN + LReLU → 320ch, [1,2,2]下采样
    ↓  (Bottleneck: 320ch, [3, 12, 12] spatial)
    ↓
[Decoder]: 5个阶段，逐步上采样 + 跳跃连接 + 深层监督
    ↓
输出: [11, 48, 192, 192]
```

### 3.3 架构设计决策分析

**通道数配置** [32, 64, 128, 256, 320, 320]:
- 前4层遵循标准UNet的2倍递增
- 后2层保持320不变，避免参数过多
- 相比典型ResNet的[64,128,256,512]，通道数更保守，适合中等规模医学数据

**各向异性处理**:
- Stage 1: kernel [1,3,3], stride [1,1,1] → 保持z轴分辨率
- Stage 2: kernel [3,3,3], stride [1,2,2] → z轴仍不下采样
- Stage 3-5: z轴开始下采样
- 这种渐进式下采样策略在保持z轴信息的同时逐步压缩空间

**Deep Supervision (深层监督)**:
- 5个解码器输出层均参与损失计算
- 权重按指数衰减: [1/2, 1/4, 1/8, 1/16, 0] → 归一化后 [0.533, 0.267, 0.133, 0.067, 0]
- 最高分辨率输出占主导权重（53.3%），最低分辨率输出不参与损失计算

### 3.4 模型参数规模估算

基于架构参数粗略估算：

| 组件 | 参数量 (约) |
|------|-----------|
| Encoder Stage 1 | ~7K |
| Encoder Stage 2 | ~55K |
| Encoder Stage 3 | ~221K |
| Encoder Stage 4 | ~885K |
| Encoder Stage 5 | ~1.38M |
| Encoder Stage 6 | ~1.84M |
| Decoder (5 stages) | ~3.6M |
| Output layer | ~3.5K |
| **总计** | **~8.0M** |

总参数量约800万，属于中等规模的3D分割网络。

### 3.5 训练配置分析

**优化器选择**:
- SGD with Nesterov momentum (momentum=0.99)
- 相比Adam，SGD在小数据集上泛化能力更好
- Nesterov加速梯度提供了更平滑的收敛

**学习率策略**:
- 初始: 1e-2 (较大，适合从头训练)
- 调度: PolyLR → `lr = initial_lr * (1 - epoch/num_epochs)^0.9`
- 1000 epochs总计: 250K iterations (250 steps/epoch × 1000)

**Batch Size分析**:
- batch_size=2，配合patch_size [48, 192, 192]
- 单GPU约需显存: 2 × 1 × 48 × 192 × 192 × 4 bytes ≈ 14MB（输入）
- 加上中间特征图和梯度，显存需求约8-12GB
- 适合主流GPU（如RTX 3090/4090, A100等）

### 3.6 损失函数设计

**DC_and_CE_loss**:
```
Loss = 1.0 × DiceLoss + 1.0 × CrossEntropyLoss
```

- DiceLoss: 直接优化分割重叠度，处理类别不平衡
- CELoss: 提供像素级分类监督，梯度更稳定
- 不使用背景Dice: 避免背景主导损失
- 平滑因子: 1e-5，防止除零

**Deep Supervision加权**:
- 高层输出（大分辨率）权重高，低层输出权重低
- 这种设计符合直觉：最终输出最接近GT，应获得最高权重

### 3.7 数据增强策略

nnU-Net的数据增强是精心设计的多层次组合：

| 类别 | 增强 | 概率 | 作用 |
|------|------|------|------|
| 空间 | 旋转+缩放 | 100% | 增加几何不变性 |
| 空间 | 镜像翻转 | 100% | 利用解剖对称性 |
| 强度 | 高斯噪声 | 10% | 模拟扫描噪声 |
| 强度 | 高斯模糊 | 20% | 模拟运动/分辨率变化 |
| 强度 | 亮度 | 15% | 模拟扫描参数差异 |
| 强度 | 对比度 | 15% | 模拟窗宽窗位差异 |
| 强度 | 低分辨率 | 25% | 模拟不同重建算法 |
| 强度 | Gamma | 40% | 模拟显示/采集差异 |

**增强策略评估**:
- 空间增强概率100%是因为3D医学数据样本量有限，需要充分利用几何变换
- 强度增强累积概率较高，但各增强独立应用，实际组合多样
- 各向异性数据使用dummy 2D增强（面内旋转±180°），更符合数据特性

---

## 4. 模型评估

### 4.1 评估指标体系

#### 训练阶段 (在线评估)
- **Pseudo Dice**: 基于验证patch的累计统计，非最终指标
- **EMA Dice**: 指数移动平均的Dice，用于选择最佳检查点
- **训练/验证损失**: 监控过拟合

#### 最终评估 (离线评估)
- **Dice Score**: 2×TP / (2×TP + FP + FN)
- **IoU (Jaccard)**: TP / (TP + FP + FN)
- **逐类指标**: 每个类别的TP、FP、FN、TN
- **Foreground Mean**: 所有前景类指标的平均值

### 4.2 当前训练状态

| 项目 | 状态 |
|------|------|
| fold_0 | 已完成 (checkpoint_final.pth) |
| fold_1~4 | 待训练 |
| 交叉验证汇总 | 待完成 |
| 最终评估报告 | 待生成 |

**说明**: 由于仅完成了fold_0的训练，且训练日志文件未保存或未找到，目前无法提供具体的Dice Score等定量评估指标。需要完成全部5折交叉验证并运行`accumulate_cv_results`后，才能获得完整的评估结果。

### 4.3 评估建议

1. **完成全5折训练**: 确保评估的统计可靠性
2. **逐类分析**: 重点关注结石(标签1)和腺体(标签2)的Dice
3. **案例级分析**: 识别失败案例，分析原因（小结石、低对比度等）
4. **与临床评分对比**: 将分割指标与医生难度评分进行关联分析

---

## 5. 下游分析流水线

### 5.1 结石特征提取

项目通过`scripts/结石综合特征.py`实现了一套完整的特征提取流水线：

```
分割结果 (labelsTr)
    ↓
[1] 腺体连通域清洗: 去除<10000体素的小连通域
    ↓
[2] 结石几何特征提取
    ├── 体积 (volume_voxels, volume_mm3)
    ├── 表面积 (surface_area_mm2)
    ├── 等效直径 (equivalent_diameter_mm)
    ├── Feret直径 (max_feret_diameter_mm)
    ├── 主轴长度 (major/minor_axis_length_mm)
    ├── 轴比 (axis_ratio_major_minor)
    ├── 包围盒尺寸 (bbox_*)
    ├── 球形度 (sphericity)
    └── 紧密度 (compactness)
    ↓
[3] 空间关系特征提取
    ├── 结石-腺体关系 (inner/intersect/outer)
    ├── 取出距离 (extraction_distance_mm)
    ├── 表面距离 (min/max_surface_dist_voxels)
    ├── 垂直距离 (vertical_distance_mm)
    └── LR连线距离 (lr_line_distance_mm)
    ↓
stone_features_combined.csv (综合特征文件)
```

### 5.2 特征统计

从`stone_features_combined.csv`中提取的特征统计（86颗结石，来自50个病例）：

**结石体积分布**:
- 范围: 0.18 ~ 2147.2 mm³
- 中位数: ~50-60 mm³
- 大部分小结石 (< 200 mm³)，少数大结石 (> 500 mm³)

**结石-腺体关系**:
- inner: 结石位于腺体内部
- intersect: 结石与腺体边界相交
- outer: 结石位于腺体外部

**难度评分分布** (19个有标签的病例):
| 难度 | 数量 |
|------|------|
| 1 (最简单) | 4 |
| 2 | 2 |
| 3 | 2 |
| 4 (最困难) | 2 |

### 5.3 LightGBM难度预测模型

- **目标**: 基于结石特征预测4分类难度
- **特征数**: 33个单结石特征
- **样本数**: 10个匹配样本
- **当前状态**: 数据预处理和模型训练脚本已准备，但脚本文件为空，待实现

---

## 6. 模型可解释性

### 6.1 架构层面的可解释性

**nnU-Net自配置的可解释性价值**:
- 网络深度（6层编码器）由图像尺寸和patch size共同决定
- 各向异性卷积核 [1,3,3] 的选择反映了z轴信息的重要性
- InstanceNorm而非BatchNorm的选择适合小batch size场景
- LeakyReLU而非ReLU的选择提供了更好的梯度流

**数据集指纹驱动的设计**:
- 间距 → 决定了重采样目标和各向异性处理策略
- 强度分布 → 决定了CTNormalization的参数
- 图像尺寸 → 决定了patch size和网络深度
- 前景占比 → 决定了oversampling策略

### 6.2 特征层面的可解释性

**结石特征与临床意义**:
- 结石体积/直径 → 直接影响手术难度（大结石更难取出）
- 球形度/轴比 → 形态不规则增加取出难度
- 结石-腺体关系 → 内部结石需要切开腺体，外部结石相对容易
- 取出距离 → 量化了结石到体表/开口的距离
- 垂直距离 → 反映结石在垂直方向上的位置

**LightGBM的特征重要性**（待训练后分析）:
- 可提供哪些特征对难度预测贡献最大
- 帮助理解临床决策的关键因素

### 6.3 建议的可解释性增强

| 方法 | 目的 | 实现难度 |
|------|------|---------|
| Grad-CAM | 可视化模型关注区域 | 中等 |
| Segmentation Uncertainty | 评估预测可靠性 | 低 |
| Feature Map Visualization | 理解中间层表征 | 中等 |
| SHAP for LightGBM | 解释难度预测 | 低 |
| Per-case Error Analysis | 识别失败模式 | 低 |

---

## 7. 技术栈总结

| 组件 | 技术选型 | 版本 |
|------|---------|------|
| 深度学习框架 | PyTorch | ≥2.0 |
| 分割框架 | nnU-Net v2 | latest |
| 网络架构 | PlainConvUNet | dynamic_network_architectures |
| 图像处理 | SimpleITK, NiBabel | - |
| 数据处理 | NumPy, SciPy, Pandas | - |
| 机器学习 | LightGBM | latest |
| 数据增强 | batchgenerators v2 | latest |
| 文件格式 | NIfTI (.nii.gz) | - |

---

## 8. 当前不足与改进建议

### 8.1 数据层面

1. **样本量有限**: 64例，对于深度学习而言偏少，建议考虑数据增强或迁移学习
2. **难度标签稀少**: 仅19例有难度评分，10例匹配特征，不足以训练稳定的LightGBM模型
3. **类别不平衡**: 结石类（label 1）体素占比远小于背景和骨骼

### 8.2 训练层面

1. **仅完成1折**: 需要完成全部5折交叉验证以获得可靠的评估结果
2. **缺少训练日志**: 建议保留完整的训练日志以便回溯分析
3. **未进行超参数搜索**: nnU-Net的默认配置可能不是最优

### 8.3 评估层面

1. **缺少定量结果**: 需要生成summary.json评估报告
2. **缺少与baseline对比**: 建议与其他方法（如3D U-Net, SegResNet等）比较
3. **缺少临床验证**: 需要与临床专家评估结果进行对比

### 8.4 建议的下一步工作

1. **短期** (1-2周):
   - 完成fold_1~4的训练
   - 生成交叉验证评估报告
   - 运行LightGBM训练并分析特征重要性

2. **中期** (1-2月):
   - 收集更多标注数据
   - 尝试ResEnc U-Net等变体
   - 实现Grad-CAM可解释性分析

3. **长期** (3-6月):
   - 临床验证研究
   - 模型部署（Slicer插件）
   - 多中心数据验证

---

## 附录

### A. 关键文件清单

| 文件 | 说明 |
|------|------|
| `nnUNet_raw/Dataset001_XXY/dataset.json` | 数据集定义 |
| `nnUNet_preprocessed/Dataset001_XXY/dataset_fingerprint.json` | 数据指纹 |
| `nnUNet_preprocessed/Dataset001_XXY/nnUNetPlans.json` | 网络计划 |
| `nnUNet_preprocessed/Dataset001_XXY/splits_final.json` | 数据划分 |
| `nnUNet_results/.../fold_0/checkpoint_final.pth` | 模型权重 |
| `test/stone_features_combined.csv` | 结石特征 |
| `asset/病历号` | 解剖标志点 |
| `asset/难度评分` | 难度评分 |
| `LightGBM/data/processed/stone_difficulty_dataset.csv` | 难度预测数据集 |

### B. 参考文献

1. Isensee, F., et al. "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation." Nature Methods, 18(2), 203-211, 2021.
2. Isensee, F., et al. "nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation." arXiv:2404.09556, 2024.
3. Ronneberger, O., et al. "U-Net: Convolutional Networks for Biomedical Image Segmentation." MICCAI, 2015.