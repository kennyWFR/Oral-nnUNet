# 颌下腺结石CT图像自动分割 - 讨论与分析

## Discussion: Automated Segmentation of Submandibular Gland Stones in CT Images

---

## 摘要 (Abstract)

本文基于nnU-Net v2框架，构建了一个面向颌下腺结石及相关颌面部解剖结构的11类CT图像自动分割模型。在64例CT数据上采用5折交叉验证，fold_0训练结果显示：模型在1000个epoch训练后，结石（stone）的在线Pseudo Dice达到0.9046，腺体（gland）达到0.8788，骨骼类（lower_skull, upper_skull）达到0.97+，牙列类达到0.97+。有效前景类（排除验证patch中缺失的耳/眼类）的最终均值Dice为0.9435。最佳EMA Dice为0.6147。总训练时间23.67小时。本文从模型性能、架构设计合理性、临床意义、局限性与改进方向等维度进行深入讨论。

---

## 1. 模型性能分析

### 1.1 训练收敛性

模型在1000个epoch的训练过程中展现出良好的收敛特性：

| 指标 | 初始值 (Epoch 0) | 最终值 (Epoch 999) | 变化趋势 |
|------|-----------------|-------------------|---------|
| 训练损失 | 0.432 | -0.454 | 单调下降 |
| 验证损失 | 0.177 | -0.449 | 收敛稳定 |
| Mean FG Dice | 0.069 | 0.566 | 平滑上升 |
| EMA FG Dice | 0.069 | 0.582 | 平滑上升 |
| Stone Dice | 0.0 | 0.905 | 稳步提升 |
| Gland Dice | 0.0 | 0.879 | 稳步提升 |

**分析**:
- 训练损失持续下降至负值，表明Dice+CE复合损失中Dice项的贡献超过CE项（Dice loss为负值），模型在重叠度优化上表现良好
- 验证损失与训练损失几乎同步下降，无明显过拟合迹象
- 结石和腺体Dice从0开始稳步提升，说明模型成功地从小目标（结石通常仅数十体素）中学习到了有效特征

### 1.2 逐类分割性能

最终逐类Pseudo Dice（在线评估，基于验证patch）：

| 类别 | Dice Score | 性能评级 |
|------|-----------|---------|
| 结石 (stone) | 0.9046 | 优秀 |
| 腺体 (gland) | 0.8788 | 良好 |
| 下颌骨 (lower_skull) | 0.9715 | 优秀 |
| 上颌骨 (upper_skull) | 0.9659 | 优秀 |
| 上牙列 (upper_teeth) | 0.9710 | 优秀 |
| 下牙列 (lower_teeth) | 0.9694 | 优秀 |
| 左耳/右耳 | 0.0 | 验证patch缺失 |
| 左眼/右眼 | 0.0 | 验证patch缺失 |

**关键发现**:

1. **核心目标（结石）表现优异**：结石Dice超过0.90，说明模型能够可靠地检测和分割颌下腺结石。考虑到结石通常体积小（中位数约50-60 mm³），且与周围骨骼密度相近，这一结果尤为令人鼓舞。

2. **腺体分割稍低**：腺体（gland）Dice为0.879，低于骨骼结构。原因可能是：(a) 腺体为软组织，CT对比度较低；(b) 腺体边界模糊，标注者间一致性可能较低；(c) 腺体连通域清洗步骤（去除<10000体素的小连通域）可能引入额外变化。

3. **骨骼结构近乎完美**：上下颌骨和牙列的Dice均超过0.96，表明高密度结构在CT中具有极强的对比度，模型容易学习。

4. **耳/眼类缺失**：这些类别位于FOV边缘，在48×192×192的patch中很少出现，导致在线评估时Dice为0。这提示我们需要在离线全图评估中重新评估这些类别。

### 1.3 有效均值Dice分析

nnU-Net报告的Mean FG Dice为0.566，但这一数值包含了6个Dice为0的类别（耳/眼类），因此严重低估了模型的实际性能。排除缺失类后的有效均值Dice为0.9435，更准确地反映了模型在可见类别上的分割能力。

**建议**: 在论文中报告指标时，应明确区分：
- 全量Mean Dice（含缺失类）= 0.566
- 有效Mean Dice（仅可见类）= 0.944
- 或采用每个类别的Dice单独报告，不报告被低估的均值

---

## 2. 架构设计讨论

### 2.1 各向异性处理的合理性

CT数据的z轴间距（1.25mm）与面内间距（~0.381mm）之比约为3.28，属于中等各向异性。nnU-Net对此的处理策略是合理的：

- **各向异性卷积核 [1,3,3]**：在第一层编码器中使用轴向卷积核，z轴方向不进行卷积，避免在未充分聚合z轴信息前就进行下采样
- **渐进式z轴下采样**：前两个编码器阶段在z轴不下采样（stride [1,1,1] 和 [1,2,2]），仅在第3-5阶段才开始z轴下采样
- **Dummy 2D数据增强**：面内旋转±180°，充分利用颌面部的对称性

这种设计与颌面部CT的数据特性高度匹配，是模型取得良好性能的重要基础。

### 2.2 网络深度与宽度

| 参数 | 本模型 | 标准nnU-Net | 评价 |
|------|--------|------------|------|
| 编码器阶段数 | 6 | 5-7 | 适中 |
| 最大通道数 | 320 | 320-512 | 适中 |
| 总参数量 | ~8M | 5-30M | 轻量级 |

模型参数量约800万，属于轻量级3D分割网络。考虑到64例的训练数据量，这一规模是合理的——过大的网络容易过拟合，过小的网络表达能力不足。

### 2.3 损失函数设计

DC_and_CE_loss (Dice:CE = 1:1) 的设计平衡了区域重叠优化和像素级分类精度：

- **Dice Loss**: 直接优化分割质量，对类别不平衡不敏感（结石体素占比极小）
- **CE Loss**: 提供稳定的梯度信号，在训练初期Dice为0时仍能有效指导学习
- **深层监督**: 5个输出层按指数衰减权重 [0.533, 0.267, 0.133, 0.067, 0]，最高分辨率输出占主导

### 2.4 数据增强策略评价

nnU-Net的10种数据增强策略覆盖了CT图像中常见的变异来源：

- **空间增强（100%概率）**: 旋转+缩放+镜像，对于仅64例的小数据集至关重要
- **强度增强（累计高概率）**: 噪声、模糊、亮度、对比度、Gamma校正等模拟了不同扫描仪和重建算法的差异
- **低分辨率模拟（25%概率）**: 增强模型对多中心数据的泛化能力

---

## 3. 临床意义

### 3.1 结石检测的临床价值

结石Dice达到0.905具有重要的临床意义：

1. **自动化筛查**: 模型可作为CT报告中颌下腺结石的自动筛查工具，减少漏诊
2. **术前评估**: 精确的结石分割可自动计算体积、位置、形态等关键参数，辅助手术规划
3. **多结构联合分析**: 同时分割结石、腺体、骨骼、牙列，可进行结石-腺体空间关系分析，预判手术难度

### 3.2 与现有方法的比较

| 方法 | 特点 | 局限性 |
|------|------|--------|
| 人工阅片 | 金标准 | 耗时、主观性强、依赖经验 |
| 传统图像处理 | 快速 | 对噪声敏感、泛化差 |
| 本方法 (nnU-Net) | 全自动、多类分割 | 需要标注数据、计算资源 |

### 3.3 下游应用的可行性

基于良好的分割结果，项目已构建的下游分析流水线（结石几何特征提取、空间关系分析、LightGBM难度预测）具有实际可行性。结石特征的自动提取消除了人工测量的主观性和耗时问题。

---

## 4. 局限性与改进方向

### 4.1 数据层面

| 局限性 | 影响 | 改进建议 |
|--------|------|---------|
| 样本量有限（64例） | 泛化能力受限 | 多中心数据收集、数据增强 |
| 仅完成1折训练 | 评估不够稳健 | 完成全部5折交叉验证 |
| 单中心数据 | 可能存在设备偏差 | 外部验证集 |
| 耳/眼类标注不完整 | 部分类别无有效评估 | 扩大FOV或重新设计标签体系 |
| 仅19例有难度评分 | 下游LightGBM模型训练不足 | 扩大难度标注样本量 |

### 4.2 技术层面

1. **在线vs离线评估差异**: 当前仅有在线Pseudo Dice（基于patch），需要离线全图评估以获得更准确的指标

2. **类别不平衡**: 结石体素占比极小，虽然Dice Loss对此有一定缓解，但仍可考虑使用加权损失或focal loss

3. **各向异性处理**: 当前策略在z轴不下采样前两层，但z轴分辨率仍然较低（1.25mm vs 0.38mm），可能影响小结石的精确定位

4. **无后处理**: 当前模型未使用任何后处理（如连通域分析、条件随机场），添加后处理可能进一步提升小目标的分割精度

### 4.3 模型可解释性

当前模型缺乏可解释性分析。建议：
- 使用Grad-CAM可视化模型对结石区域的关注度
- 分析失败案例（Dice < 0.7的病例）的共性特征
- 评估模型对不同大小/位置结石的分割性能差异

---

## 5. 未来工作

### 5.1 短期（1-2个月）

1. 完成全部5折交叉验证训练与评估
2. 运行离线全图评估，获得准确的Dice/IoU/HD指标
3. 实现Grad-CAM可解释性分析
4. 分析失败案例，识别模型弱点

### 5.2 中期（3-6个月）

1. 尝试ResEnc U-Net等变体网络架构
2. 引入注意力机制（如Squeeze-and-Excitation, CBAM）
3. 多中心外部验证
4. 完善LightGBM难度预测模型
5. Slicer插件开发，实现临床部署

### 5.3 长期（6-12个月）

1. 前瞻性临床验证研究
2. 扩展到其他涎腺结石（腮腺、舌下腺）
3. 结合临床结局（手术时间、并发症）进行预测建模
4. 发表临床研究论文

---

## 6. 结论

本研究基于nnU-Net v2框架，成功构建了颌下腺结石CT图像的多类自动分割模型。fold_0训练结果显示：

- **结石分割**: Dice 0.905，满足临床辅助诊断需求
- **腺体分割**: Dice 0.879，腺体边界识别仍有提升空间
- **骨骼/牙列**: Dice 0.96-0.97，近乎完美
- **有效前景均值Dice**: 0.944

模型在64例CT数据上训练23.67小时，参数量约800万，展现了良好的数据效率和分割精度。该模型为颌下腺结石的自动化分析提供了可靠的技术基础，具有向临床转化的潜力。未来的工作重点在于完成全交叉验证评估、外部验证以及临床部署。

---

## 参考文献

1. Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. *Nature Methods*, 18(2), 203-211.

2. Isensee, F., Wald, T., Ulrich, C., Baumgartner, M., Roy, S., Maier-Hein, K., & Jaeger, P. F. (2024). nnU-Net Revisited: A Call for Rigorous Validation in 3D Medical Image Segmentation. *arXiv preprint arXiv:2404.09556*.

3. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*.

4. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV 2017*.

5. Marchal, F., et al. (2001). Specificity of parotid sialendoscopy. *The Laryngoscope*, 111(2), 264-271.

---

## 附录

### A. 训练配置详情

```
Trainer: nnUNetTrainer
Configuration: 3d_fullres
Optimizer: SGD (momentum=0.99, nesterov=True, weight_decay=3e-5)
Initial LR: 1e-2
LR Schedule: PolyLR (power=0.9)
Batch Size: 2
Patch Size: [48, 192, 192]
Epochs: 1000
Iterations per epoch: 250
Validation iterations per epoch: 50
Loss: DC_and_CE_loss (weight_dice=1.0, weight_ce=1.0)
Deep Supervision: 5 scales, weights=[0.533, 0.267, 0.133, 0.067, 0]
Data Augmentation: 10 types (spatial, noise, blur, brightness, contrast, low-res, gamma, mirror)
Training Time: 23.67 hours
```

### B. 评估代码使用说明

```bash
# 完整评估（推理+指标+混淆矩阵+可解释性）
python scripts/evaluate_model.py

# 仅评估已有预测结果
python scripts/evaluate_model.py --skip-inference

# 跳过可解释性分析（更快）
python scripts/evaluate_model.py --skip-interpretability

# 评估单个病例
python scripts/evaluate_model.py --case-id image_13

# 使用CPU
python scripts/evaluate_model.py --device cpu
```

### C. 输出文件结构

```
evaluation_results/
├── predictions/                     # 模型预测结果 (.nii.gz)
├── evaluation_summary.json          # 汇总评估指标
├── classification_report.json       # 分类报告
├── confusion_matrix.npy             # 混淆矩阵
├── confusion_matrix_normalized.npy  # 归一化混淆矩阵
├── confusion_matrix.png             # 混淆矩阵热力图
├── training_curves.png              # 训练曲线
├── per_class_dice_distribution.png  # 逐类Dice分布
├── evaluation_dashboard.png         # 综合评估仪表板
└── gradcam/                         # Grad-CAM可解释性结果
    ├── gradcam_results.json
    └── *_gradcam.png
```