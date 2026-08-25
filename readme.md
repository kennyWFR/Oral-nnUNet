# 基于 CT 几何与影像组学特征的颌下腺结石术式难度多分类预测

**最终定稿方案说明（仓库根目录 README）**

> **研究类型**：单中心、回顾性影像人工智能研究（方法学定稿文档）  
> **任务**：非增强颌面 CT → 术前预测结石取出**术式难度等级**（有序多分类）  
> **定稿协议**：几何特征全量保留 + 折内 **mRMR-FCQ（k=12，Spearman top=100，无去相关预筛）** + **BalancedRandomForest** + **分层 4 折 OOF**  
> **主终点指标**：二次加权 Kappa（**QWK**）  
> **入模样本量**：**n = 53**（单结石 ∩ 组学提取成功 ∩ 有难度标签）

本文档仅保留**最终采纳**流程与结果；中间弃用方案不展开。配图路径相对于仓库根目录 `nnUNet/`。

---

## 目录

1. [项目结构](#1-项目结构)  
2. [研究问题与终点](#2-研究问题与终点)  
3. [材料与方法](#3-材料与方法)  
4. [最终选用特征及其中文含义](#4-最终选用特征及其中文含义)  
5. [结果（附配图）](#5-结果附配图)  
6. [可解释性（SHAP）](#6-可解释性shap)  
7. [局限与待补](#7-局限与待补)  
8. [复现与脚本索引](#8-复现与脚本索引)

---

## 1. 项目结构

```text
nnUNet/
├── readme.md                          ← 本说明（最终方案）
├── asset/                             ← 临床标签与名单
│   ├── 难度评分                       ← 病历号 ↔ 难度等级（1–5）
│   └── 病历号                         ← Landmark 可用病例名单
├── nnUNet_raw/Dataset001_XXY/         ← 原始 CT 与分割
│   ├── imagesTr / imagesTest
│   ├── labelsTr / labelsTest
│   └── labels_cleaned/                ← 腺体小连通域清洗后标签
├── scripts/                           ← 特征提取与全流程
│   ├── 难度评分全流程.py              ← 清洗→入排→几何/组学汇总入口
│   ├── 结石影像组学.py
│   ├── 难度评分_提取组学.py
│   ├── 结石几何特征.py / 结石综合特征.py
│   └── 结石难度建模_*.py              ← 早期建模试验（非定稿主路径）
├── tmp/                               ← 定稿评估 / 筛选 / 生图脚本
│   ├── grid_rad_select_mrmr_lasso.py  ← 特征筛选网格 → 定稿 mRMR-FCQ
│   ├── compare_tree_family_foldselect.py
│   ├── run_shap_stone_difficulty.py
│   ├── shap_figures_v2.py
│   └── build_slide_map_15_38_report.py
└── test/difficulty_model_trial/       ← 定稿结果与图件
    ├── scored_single_stone_geometry.csv
    ├── scored_single_stone_radiomics.csv
    ├── single_stone_with_difficulty.csv
    ├── slide_map_15_38/               ← 方法/结果主图（PPT 映射）
    ├── ppt_assets/                    ← Dice、Landmark 等上游图
    └── shap_analysis/figures_v2/      ← 混淆矩阵、SHAP、模型对比图
```

**数据流（定稿）**

```text
CT + 分割掩膜
    → 标签清洗 / 单结石筛选 / 难度对齐
    → 几何 24 维（全保留） + 结石组学 ~1316 维
    → 分层 4 折：折内 Spearman-top100 → mRMR-FCQ 选 12 维组学
    → BalancedRF 预测 → OOF 汇总（QWK / Acc / 混淆矩阵 / Recall）
    → SHAP 解释与生图
```

---

## 2. 研究问题与终点

### 2.1 临床背景（简述）

颌下腺结石取出可采取口内切开、内镜辅助、碎石或口外径路等不同术式，难度与结石位置、大小、形态及其与导管/解剖标志关系密切相关。术前若能基于常规非增强 CT 估计术式难度等级，有助于知情同意、手术规划与资源安排。

### 2.2 终点定义

| 等级 | 术式含义（本课题标签） |
|------|------------------------|
| **1** | 直接口内切开取石 |
| **2** | 内镜辅助口内切口 |
| **3** | 内镜 + 网篮（本队列几乎缺席，主分析未单列） |
| **4** | 碎石 |
| **5** | 口外切口 / 未取出 |

- **分析单位**：单结石病例（图像内结石连通域数 = 1）。  
- **主分析类别集**：{1, 2, 4, 5}。  
- **预测目标**：术前影像特征 → 难度等级（有序离散标签）。

---

## 3. 材料与方法

### 3.1 研究设计与对象

| 项目 | 内容 |
|------|------|
| 设计 | 单中心、回顾性 |
| 机构 | 北京大学口腔医院（报告用；伦理批件号待补） |
| 影像 | 非增强颌面 CT（机型 / 层厚 / kVp / mAs / 时间窗：**待补**） |
| 最终入模 | **n = 53** |
| 类别分布 | 1 = 26；2 = 17；4 = 4；5 = 6 |

**图 1. 队列形成漏斗**

![队列漏斗](test/difficulty_model_trial/slide_map_15_38/s16_cohort_funnel.png)

### 3.2 技术路线

**图 2. 定稿技术路线**

![技术路线](test/difficulty_model_trial/slide_map_15_38/s17_tech_route.png)

主要步骤：

1. 分割标签清洗（腺体小连通域体积 \< 10000 voxels 剔除）→ `labels_cleaned`  
2. 单结石筛选 + 难度评分匹配  
3. 几何特征与结石 ROI 组学提取  
4. **折内**组学筛选（mRMR-FCQ）+ 几何全保留  
5. BalancedRF；分层 4 折 OOF 评估  
6. SHAP 与结果可视化  

入口脚本：`scripts/难度评分全流程.py`。

### 3.3 上游分割与解剖 Landmark

主模型不直接输入体素，而使用分割与 Landmark 导出的结构化特征。

| 模块 | 报告用定量结果 |
|------|----------------|
| 结石分割（nnUNet） | Dice **0.855 ± 0.137**（fold_0 验证，n = 13） |
| 腺体分割 | Dice **0.873 ± 0.072** |
| Landmark（strategy2） | A / B / C 平均误差约 **3.90 / 2.69 / 2.38 mm**（n = 4）；颏棘精度待补 |

**图 3. 分割 Dice 验证**

![Dice](test/difficulty_model_trial/ppt_assets/fig_dice_validation.png)

**图 4. Landmark 误差**

![Landmark](test/difficulty_model_trial/ppt_assets/fig_landmark_errors.png)

### 3.4 特征提取总览

**图 5. 特征提取概览**

![特征提取](test/difficulty_model_trial/slide_map_15_38/s19_feature_extraction_overview.png)

**图 6. 结石组学构成（全量约 1316 维）**

![组学构成](test/difficulty_model_trial/slide_map_15_38/s28_radiomics_composition.png)

- **几何**：24 维，**始终全量入模**（不参与 mRMR）。  
- **组学**：PyRadiomics，original / LoG / wavelet 等；**仅折内筛选后的 12 维**与几何拼接。

### 3.5 特征筛选（定稿）

**图 7. 筛选漏斗（mRMR-FCQ）**

![筛选漏斗](test/difficulty_model_trial/slide_map_15_38/s20_selection_funnel.png)

| 步骤 | 定稿设定 |
|------|----------|
| 作用对象 | 仅组学；几何 24 维始终保留 |
| 近零方差 | 训练折内剔除 |
| 单变量预筛 | 与难度标签 Spearman 相关，**top = 100** |
| 多元筛选 | **mRMR-FCQ**，**k = 12** |
| 去相关预筛 | **不进行** |
| 时机 | **每一折训练集内重新筛选**（防泄漏） |

定稿配置：`mrmr|fcq|k12|top100|nodecorr`。  
网格搜索（136 组）中该配置 OOF QWK 最优（0.685），优于原 Spearman+去相关（0.651）及同网格 LASSO 族最优（0.655）。

**图 8. 特征空间压缩与 t-SNE 示意**

![tSNE](test/difficulty_model_trial/slide_map_15_38/s29_tsne_and_compression.png)

**图 9. 折内 mRMR 入选频次 / 重要性示意**

![mRMR](test/difficulty_model_trial/slide_map_15_38/s30_mrmr_selection_importance.png)

各折 12 维组学清单：`test/difficulty_model_trial/slide_map_15_38/selected_radiomics_mrmr_fcq.json`。

### 3.6 分类器、验证与评价指标

**图 10. 模型库与定稿主模型**

![模型库](test/difficulty_model_trial/slide_map_15_38/s21_model_zoo.png)

| 项目 | 定稿设定 |
|------|----------|
| 主模型 | `BalancedRandomForestClassifier` |
| 超参 | `n_estimators=500`，`sampling_strategy="all"`，`replacement=True`，`bootstrap=False`，固定 `random_state` |
| 对照 | RF、ExtraTrees、XGBoost、HistGBDT（同一特征协议与同一折划分） |
| 验证 | 分层 4 折 `StratifiedKFold`，报告 **OOF** |
| 主指标 | **QWK** |
| 次要 | Accuracy、Macro-F1、MAE、各类 Recall |
| 不报告 | 校准曲线、DCA、诺模图（多分类小样本下不作本方案主结果） |

**图 11. 评价指标框架**

![评价框架](test/difficulty_model_trial/slide_map_15_38/s24_eval_framework_replacement.png)

多数类基线 Accuracy ≈ **0.49**（恒预测为等级 1）。

---

## 4. 最终选用特征及其中文含义

### 4.1 几何特征（24 维，全量入模）

坐标系与解剖约定：基于 LPS/患者坐标系及课题定义的颏孔等 Landmark；距离单位为 **mm**（体素距离特征除外）。

#### 4.1.1 结石形态与体积

| 英文特征名 | 中文含义 | 临床解读要点 |
|------------|----------|--------------|
| `volume_mm3` | 结石体积（mm³） | 体积大往往取石更难、更倾向碎石或复杂径路 |
| `surface_area_mm2` | 结石表面积（mm²） | 反映界面大小；与形态不规则相关 |
| `equivalent_diameter_mm` | 等效球直径（mm） | 将体积折合为同体积球体直径，便于与「大小」对照 |
| `max_feret_diameter_mm` | 最大 Feret 径（mm） | 任意方向最大卡尺径，近似「最长径」 |
| `major_axis_length_mm` | 主轴长度（mm） | 惯性椭圆最长轴 |
| `minor_axis_length_mm` | 次轴长度（mm） | 惯性椭圆最短轴 |
| `axis_ratio_major_minor` | 主次轴比 | >1 表示更细长；细长结石嵌顿风险可能不同 |
| `sphericity` | 球形度 | 接近 1 更接近球体；偏离提示形态不规则 |
| `compactness` | 紧凑度 | 体积相对表面积的紧凑程度 |

#### 4.1.2 包围盒与质心位置

| 英文特征名 | 中文含义 | 临床解读要点 |
|------------|----------|--------------|
| `bbox_length_x_mm` | 轴对齐包围盒 X 向边长（mm） | 结石空间跨度（左右向，依影像坐标） |
| `bbox_length_y_mm` | 包围盒 Y 向边长（mm） | 前后向跨度 |
| `bbox_length_z_mm` | 包围盒 Z 向边长（mm） | 头足向跨度 |
| `bbox_diagonal_mm` | 包围盒空间对角线（mm） | 三维跨度综合量 |
| `centroid_x_mm` | 结石质心 X 坐标（mm） | 左右位置；与导管侧别/术野相关 |
| `centroid_y_mm` | 结石质心 Y 坐标（mm） | 前后位置 |
| `centroid_z_mm` | 结石质心 Z 坐标（mm） | 头足向高度 |

#### 4.1.3 与腺体及表面关系

| 英文特征名 | 中文含义 | 临床解读要点 |
|------------|----------|--------------|
| `extraction_distance_mm` | 取出路径相关距离（mm） | 课题定义的取出方向/路径代理距离 |
| `min_surface_dist_voxels` | 结石–腺体表面最小距离（体素） | 越小提示结石更贴近/嵌入腺体实质 |
| `max_surface_dist_voxels` | 结石–腺体表面最大距离（体素） | 相对腺体包络的最远关系 |

#### 4.1.4 与 Landmark（颏孔连线等）关系

| 英文特征名 | 中文含义 | 临床解读要点 |
|------------|----------|--------------|
| `vertical_distance_mm` | 结石质心相对 Landmark 参考的垂直距离（mm） | 反映结石相对口底/下颌平面的高低 |
| `lr_line_distance_mm` | 结石到左右 Landmark 连线的距离（mm） | 相对「颏孔连线」的前后/偏离 |
| `foot_to_left_mm` | 垂足到左侧 Landmark 的距离（mm） | 结石在左右解剖轴上的侧化位置 |
| `foot_to_right_mm` | 垂足到右侧 Landmark 的距离（mm） | **SHAP 总体贡献最高的几何特征之一** |
| `foot_lr_mid_offset_ratio` | 垂足相对左右中点的偏移比 | 无量纲；描述结石偏左/偏右程度 |

> **说明**：Landmark 几何特征的精确定义以实现脚本为准（`scripts/结石质心垂直距离.py`、`结石质心下颌连线距离.py`、`结石取出距离.py` 等）。缺 Landmark 的病例不进入完整几何入模表。

---

### 4.2 组学特征：滤波器与特征族中文释义

组学英文名通常由 **〔滤波器〕_〔特征族〕_〔特征名〕** 组成。

#### 4.2.1 滤波器前缀

| 前缀 | 中文含义 |
|------|----------|
| `original_` | 原始 CT 强度上的组学（本定稿折内入选以 LoG/小波为主） |
| `log-sigma-σ-mm-3D_` | **三维高斯–拉普拉斯（LoG）**滤波，尺度 σ（mm）；强调边缘/团块尺度结构 |
| `wavelet-XYZ_` | **三维小波**分解；X/Y/Z 各为 H（高通）或 L（低通），共 8 个子带（如 HHL、HLH、LHH） |

#### 4.2.2 特征族（真正的「特征类型」）

| 特征族 | 中文含义 |
|--------|----------|
| `firstorder_*` | **一阶统计**：强度分布（最大/最小/均值/中位数/偏度等） |
| `glcm_*` | **灰度共生矩阵**：纹理（相关、MCC、聚类阴影、逆方差、信息相关等） |
| `glszm_*` | **灰度大小区矩阵**：同质区域大小与灰阶联合分布 |
| `glrlm_*` | **灰度游程长度矩阵**：同灰度连续游程 |
| `gldm_*` | **灰度依赖矩阵**：邻域依赖程度 |
| `ngtdm_*` | **邻域灰度差矩阵**：忙碌度、对比度、强度等 |

---

### 4.3 折内 mRMR 曾入选的组学特征（并集，附中文）

下列为 4 折 mRMR 输出的**并集**（共 35 个唯一名称）。**每一折实际入模仅 12 维**，随折变化；频次 ≥2 表示跨折更稳定。

| 频次 | 英文特征名 | 中文含义（简明） |
|------|------------|------------------|
| 3 | `wavelet-HHL_glcm_MCC` | 小波 HHL 子带 · GLCM 最大相关系数（纹理复杂度） |
| 3 | `log-sigma-4-0-mm-3D_firstorder_Maximum` | LoG(σ=4 mm) · 一阶**最大强度** |
| 3 | `log-sigma-2-0-mm-3D_glszm_LargeAreaHighGrayLevelEmphasis` | LoG(σ=2) · 大面积高灰阶区强调 |
| 2 | `log-sigma-3-0-mm-3D_firstorder_Maximum` | LoG(σ=3) · 一阶最大强度 |
| 2 | `log-sigma-2-0-mm-3D_firstorder_Skewness` | LoG(σ=2) · 一阶强度**偏度** |
| 2 | `wavelet-HLH_firstorder_Mean` | 小波 HLH · 一阶**均值** |
| 2 | `wavelet-HHH_firstorder_Median` | 小波 HHH · 一阶**中位数** |
| 2 | `wavelet-HHL_glszm_SmallAreaEmphasis` | 小波 HHL · 小面积区强调（细碎纹理） |
| 2 | `wavelet-HHL_glszm_SmallAreaLowGrayLevelEmphasis` | 小波 HHL · 小面积低灰阶区强调 |
| 2 | `wavelet-LHH_ngtdm_Contrast` | 小波 LHH · NGTDM **对比度** |
| 1 | `log-sigma-5-0-mm-3D_glcm_ClusterShade` | LoG(σ=5) · GLCM 聚类阴影 |
| 1 | `log-sigma-4-0-mm-3D_firstorder_Minimum` | LoG(σ=4) · 一阶**最小强度** |
| 1 | `log-sigma-4-0-mm-3D_glszm_SmallAreaLowGrayLevelEmphasis` | LoG(σ=4) · 小面积低灰阶强调 |
| 1 | `log-sigma-3-0-mm-3D_glcm_Imc1` | LoG(σ=3) · GLCM 信息相关测度 1 |
| 1 | `log-sigma-2-0-mm-3D_glszm_SmallAreaLowGrayLevelEmphasis` | LoG(σ=2) · 小面积低灰阶强调 |
| 1 | `log-sigma-1-0-mm-3D_ngtdm_Busyness` | LoG(σ=1) · NGTDM **忙碌度** |
| 1 | `log-sigma-1-0-mm-3D_glszm_LargeAreaLowGrayLevelEmphasis` | LoG(σ=1) · 大面积低灰阶强调 |
| 1 | `wavelet-HHL_glcm_ClusterShade` | 小波 HHL · GLCM 聚类阴影 |
| 1 | `wavelet-HHL_glcm_Imc1` | 小波 HHL · GLCM IMC1 |
| 1 | `wavelet-HHL_glcm_InverseVariance` | 小波 HHL · GLCM 逆方差 |
| 1 | `wavelet-HHL_glszm_LargeAreaEmphasis` | 小波 HHL · 大面积区强调 |
| 1 | `wavelet-HHL_ngtdm_Strength` | 小波 HHL · NGTDM **强度** |
| 1 | `wavelet-HLH_glcm_ClusterShade` | 小波 HLH · GLCM 聚类阴影 |
| 1 | `wavelet-HLH_glcm_InverseVariance` | 小波 HLH · GLCM 逆方差 |
| 1 | `wavelet-HLH_glrlm_RunLengthNonUniformityNormalized` | 小波 HLH · 游程长度非均匀性（归一化） |
| 1 | `wavelet-HLH_ngtdm_Contrast` | 小波 HLH · NGTDM 对比度 |
| 1 | `wavelet-HLL_glszm_LargeAreaEmphasis` | 小波 HLL · 大面积区强调 |
| 1 | `wavelet-HHH_glcm_MCC` | 小波 HHH · GLCM MCC |
| 1 | `wavelet-HHH_glcm_Correlation` | 小波 HHH · GLCM 相关性 |
| 1 | `wavelet-HHH_gldm_SmallDependenceEmphasis` | 小波 HHH · 小依赖强调 |
| 1 | `wavelet-LHH_glcm_MCC` | 小波 LHH · GLCM MCC |
| 1 | `wavelet-LHH_ngtdm_Busyness` | 小波 LHH · NGTDM 忙碌度 |
| 1 | `wavelet-LLH_glcm_Imc2` | 小波 LLH · GLCM IMC2 |
| 1 | `wavelet-LLH_glrlm_HighGrayLevelRunEmphasis` | 小波 LLH · 高灰阶游程强调 |
| 1 | `wavelet-LLH_glszm_LargeAreaHighGrayLevelEmphasis` | 小波 LLH · 大面积高灰阶强调 |

**解释用全样本筛选示例**（SHAP 管线，非 OOF 折内清单）另见 `shap_analysis/shap_meta.json`；其中 `log-sigma-5-0-mm-3D_firstorder_Maximum`（LoG σ=5 一阶最大值）在解释模型中总体贡献突出。

---

## 5. 结果（附配图）

### 5.1 标签分布

**图 12. 难度标签分布**

![标签分布](test/difficulty_model_trial/slide_map_15_38/s27_label_baseline.png)

**图 13. 标签汇总表**

![标签表](test/difficulty_model_trial/slide_map_15_38/s27_label_table.png)

### 5.2 主模型 OOF 性能

| 指标 | 数值 |
|------|------|
| n | 53 |
| Accuracy | **0.717** |
| **QWK（主）** | **0.685** |
| Macro-F1 | **0.714** |
| MAE | **0.434** |

**各类召回率（Recall）**

| 类别 | Recall |
|------|--------|
| 1 直接口内切开 | 0.654 |
| 2 内镜辅助口内 | 0.765 |
| 4 碎石 | 1.000 |
| 5 口外/未取出 | 0.667 |

**图 14. 主模型评估卡（含混淆矩阵示意）**

![主评估](test/difficulty_model_trial/slide_map_15_38/s31_32_main_model_eval.png)

**图 15. 定稿 BalancedRF OOF 混淆矩阵（计数）**

![混淆矩阵](test/difficulty_model_trial/shap_analysis/figures_v2/balancedrf_confusion_matrix.png)

**表. OOF 混淆矩阵（真实 × 预测）**

| 真实 \ 预测 | 1 | 2 | 4 | 5 | 行合计 |
|-------------|---|---|---|---|--------|
| 1 | 17 | 7 | 0 | 2 | 26 |
| 2 | 3 | 13 | 0 | 1 | 17 |
| 4 | 0 | 0 | 4 | 0 | 4 |
| 5 | 0 | 0 | 2 | 4 | 6 |

**解读（Results 风格）**：相邻术式 1 与 2 为主要混淆来源；等级 4 在本内部验证中全部正确，但样本仅 4 例，外推需谨慎；等级 5 中 2 例被预测为 4。

**图 16. 行归一化混淆矩阵（召回视角）**

![混淆矩阵归一化](test/difficulty_model_trial/shap_analysis/figures_v2/balancedrf_confusion_matrix_norm.png)

### 5.3 与对照算法比较

| 模型 | Acc | QWK | Macro-F1 | MAE |
|------|-----|-----|----------|-----|
| HistGBDT | 0.604 | 0.451 | 0.622 | 0.660 |
| ExtraTrees | 0.566 | 0.462 | 0.501 | 0.717 |
| RF | 0.604 | 0.502 | 0.569 | 0.660 |
| XGBoost | 0.642 | 0.528 | 0.672 | 0.623 |
| **BalancedRF（定稿）** | **0.717** | **0.685** | **0.714** | **0.434** |

**图 17. 多模型 QWK 比较**

![QWK比较](test/difficulty_model_trial/slide_map_15_38/s32_model_comparison_qwk.png)

**图 18. 多指标分组柱状图**

![指标柱图](test/difficulty_model_trial/shap_analysis/figures_v2/model_compare_metrics_bars.png)

**图 19. 多指标雷达图**

![雷达图](test/difficulty_model_trial/shap_analysis/figures_v2/model_compare_radar.png)

**图 20. 相对最差模型的 ΔQWK**

![Delta QWK](test/difficulty_model_trial/shap_analysis/figures_v2/model_compare_delta_qwk.png)

### 5.4 特征消融与分层召回

**图 21. 几何 alone vs 几何+组学（消融）**

![消融](test/difficulty_model_trial/slide_map_15_38/s33_34_feature_ablation.png)

**图 22. 各类 Recall 热图**

![召回热图](test/difficulty_model_trial/slide_map_15_38/s35_36_recall_heatmap.png)

### 5.5 临床转化页说明（本方案不作 DCA/诺模图）

**图 23. 小样本多分类下临床决策图替代说明**

![临床替代](test/difficulty_model_trial/slide_map_15_38/s37_38_clinical_replacement.png)

---

## 6. 可解释性（SHAP）

在定稿特征协议下拟合 BalancedRF，以 TreeSHAP 估计各类贡献（`mean(|SHAP|)`）。**SHAP 用于解释，不替代折内 mRMR 筛选。**

**图 24. 几何 / 组学总体贡献分面**

![SHAP总体](test/difficulty_model_trial/shap_analysis/figures_v2/shap_overall_geo_vs_rad.png)

**图 25. 多分类堆叠贡献（几何 / 组学分面）**

![SHAP堆叠](test/difficulty_model_trial/shap_analysis/figures_v2/shap_stacked_geo_vs_rad.png)

**图 26. 多分类 SHAP 热力图（推荐作为论文主图之一，无 3D 遮挡问题）**

![SHAP热力图](test/difficulty_model_trial/shap_analysis/figures_v2/shap_multiclass_heatmap.png)

**图 27. 多分类 3D 贡献柱图（示意；Matplotlib 3D 深度排序有局限）**

![SHAP 3D](test/difficulty_model_trial/shap_analysis/figures_v2/shap_multiclass_3d_bars.png)

**主要发现（解释层）**

1. 几何中 `foot_to_right_mm`（垂足至右侧 Landmark 距离）总体贡献居前，提示**结石相对颏孔轴的侧化位置**与术式难度相关。  
2. 组学中 LoG 尺度上的 `firstorder_Maximum`（局部滤波后最大强度）对高难度等级（尤其 5）贡献突出，提示**结石致密/钙化峰值**信息有补充价值。  
3. 质心坐标与垂直距离等解剖位置特征稳定进入高贡献区，与临床「位置决定径路」一致。

完整排序：`test/difficulty_model_trial/shap_analysis/figures_v2/rank_overall.csv`。

---

## 7. 局限与待补

1. **单中心、回顾性、n = 53**，等级 4/5 样本极少，点估计不稳定。  
2. 标签等级 **3** 缺席，有序尺度不完整。  
3. 扫描参数、时间窗、伦理批件、人口学基线表等**待补**后才适合投稿级 Methods。  
4. Landmark 精度样本小；几何特征误差会传导至模型。  
5. 未纳入年龄、既往手术、结石成分等**临床变量**。  
6. 证据等级为**内部重采样（分层 OOF）**，尚无独立外院验证。  
7. 未报告校准 / DCA / 诺模图；若期刊要求，需另行设计二分类或更大样本协议。

---

## 8. 复现与脚本索引

### 8.1 一句话定稿协议

> **单结石 n=53 → 几何 24 维全保留 + 折内 Spearman-top100 → mRMR-FCQ 选 12 维组学 → BalancedRF(500) → 分层 4 折 OOF；主指标 QWK = 0.685，Accuracy = 0.717。**

### 8.2 关键命令

```powershell
# 全流程（几何；组学按环境）
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "scripts\难度评分全流程.py" --skip-radiomics
& "C:\Users\Junbo\miniconda3\envs\pyrad39\python.exe" "scripts\难度评分全流程.py" --only-radiomics

# 筛选网格（耗时）
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "tmp\grid_rad_select_mrmr_lasso.py"

# SHAP 与生图
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "tmp\run_shap_stone_difficulty.py"
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "tmp\shap_figures_v2.py"
```

### 8.3 关键产物路径速查

| 内容 | 路径 |
|------|------|
| 本 README | `readme.md` |
| 方法/结果主图 | `test/difficulty_model_trial/slide_map_15_38/` |
| 上游 Dice/Landmark 图 | `test/difficulty_model_trial/ppt_assets/` |
| 混淆矩阵与 SHAP 图 | `test/difficulty_model_trial/shap_analysis/figures_v2/` |
| 折内组学清单 | `slide_map_15_38/selected_radiomics_mrmr_fcq.json` |
| 筛选 verdict | `grid_rad_select_mrmr_lasso_strat4_verdict.json` |

---

*文档版本：对应定稿协议 `mrmr|fcq|k12|top100|nodecorr` + BalancedRF + Stratified 4-fold OOF。*  
*配图均可在 Markdown 预览中直接打开；若图片未显示，请确认以仓库根目录为相对路径基准。*
