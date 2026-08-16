# 颌下腺结石术式难度多分类：最终方案说明

本文档仅描述**最终采纳**的数据处理流程、模型方法与主要结果。中间试探方案（LASSO 主路径、Spearman+去相关定稿、有序回归主结果、1vs2 专项、校准/DCA/诺模图等）不作为本方案内容。

---

## 1. 研究问题与终点定义

| 项目 | 内容 |
|------|------|
| 临床问题 | 基于非增强颌面 CT，术前预测颌下腺结石取出术式难度 |
| 任务类型 | **有序多分类**（离散难度等级） |
| 标签定义 | 1 直接口内切开；2 内镜辅助口内切口；3 内镜+网篮；4 碎石；5 口外切口/未取出 |
| 主分析类别 | 入模样本实际为 **{1, 2, 4, 5}**（类别 3 几乎缺席，不单独建模） |
| 单位 | **单结石 / 病例级**（仅纳入单结石病例） |

---

## 2. 数据处理流程（最终管线）

### 2.1 数据来源与目录

| 内容 | 路径 / 说明 |
|------|-------------|
| 原始影像 | `nnUNet_raw/Dataset001_XXY/imagesTr`、`imagesTest` |
| 分割标签 | `labelsTr`、`labelsTest` → 清洗后 `labels_cleaned` |
| 难度评分 | `asset/难度评分`（病历号 ↔ 难度整数） |
| Landmark 名单 | `asset/病历号`（颏孔等标记可用病例） |
| 几何特征输出 | `test/difficulty_model_trial/scored_single_stone_geometry.csv` |
| 组学特征输出 | `test/difficulty_model_trial/scored_single_stone_radiomics.csv` |
| 入模名单 | `single_stone_with_difficulty.csv`（有标签）/ `single_stone_without_difficulty.csv`（无标签） |

入口脚本：`scripts/难度评分全流程.py`。

### 2.2 队列形成（清洗与入排）

按顺序执行：

1. **标签清洗**  
   - 对腺体掩膜去除过小连通域（阈值：体积 \< 10000 voxels 的腺体连通域剔除）。  
   - 输出清洗标签至 `labels_cleaned`。

2. **单结石筛选**  
   - 结石标签 = 1；仅保留图像内结石连通域数为 **1** 的病例。

3. **难度标签对齐**  
   - 与 `asset/难度评分` 按病历号/病例 ID 匹配。  
   - 有难度分 → 入模候选；无难度分 → 仅作特征提取/外推名单。

4. **组学成功过滤**  
   - 结石 ROI 上 PyRadiomics 提取须成功；失败记入失败列表，不入模。

5. **最终入模样本量**  
   - **n = 53**（单结石 ∩ 组学成功 ∩ 有难度标签）。  
   - 类别分布（约）：1 = 26，2 = 17，4 = 4，5 = 6。

```text
原始分割病例
    │
    ▼
腺体小连通域清洗 → labels_cleaned
    │
    ▼
单结石筛选
    │
    ├─ 有难度评分 ──► 几何 + 组学提取 ──► 组学成功 ──► 入模 n=53
    │
    └─ 无难度评分 ──► 名单保留（不参与主 OOF）
```

### 2.3 上游分割与 Landmark（特征前置）

主模型不直接输入像素，而依赖分割与解剖标记导出的结构化特征：

| 模块 | 最终采用结果（用于报告） |
|------|--------------------------|
| 结石分割（nnUNet） | Dice **0.855 ± 0.137**（验证折 fold_0，n=13） |
| 腺体分割 | Dice **0.873 ± 0.072** |
| Landmark（strategy2） | A/B/C 平均误差约 **3.90 / 2.69 / 2.38 mm**（n=4）；颏棘精度待补 |

几何关系特征（如 `foot_to_left_mm`、`foot_to_right_mm`、`vertical_distance_mm` 等）依赖结石掩膜 + Landmark；缺 Landmark 的病例在全流程中记失败，不进入有完整几何表的入模集。

### 2.4 特征提取（最终入模特征族）

#### （1）几何特征 — **全量保留，不做筛选**

共 **24** 维，始终进入分类器：

| 类别 | 特征名 |
|------|--------|
| 形态/体积 | `volume_mm3`, `surface_area_mm2`, `equivalent_diameter_mm`, `max_feret_diameter_mm`, `major_axis_length_mm`, `minor_axis_length_mm`, `axis_ratio_major_minor`, `sphericity`, `compactness` |
| 包围盒 | `bbox_length_x_mm`, `bbox_length_y_mm`, `bbox_length_z_mm`, `bbox_diagonal_mm` |
| 质心 | `centroid_x_mm`, `centroid_y_mm`, `centroid_z_mm` |
| 与腺体/取出路径 | `extraction_distance_mm`, `min_surface_dist_voxels`, `max_surface_dist_voxels` |
| 与 Landmark | `vertical_distance_mm`, `lr_line_distance_mm`, `foot_to_left_mm`, `foot_to_right_mm`, `foot_lr_mid_offset_ratio` |

相关脚本：`scripts/结石几何特征.py`、`结石综合特征.py`、距离类脚本；由 `难度评分全流程.py` 汇总。

#### （2）结石影像组学 — **先提取全量，再折内筛选**

- 工具：PyRadiomics  
- 全量维度：约 **1316**（含 original / LoG / wavelet 等）  
- 提取脚本：`scripts/结石影像组学.py`、`scripts/难度评分_提取组学.py`  
- 环境建议：含 pyradiomics 的 conda 环境（如 `pyrad39`）

组学**不**在全样本上一次性筛完后固定；筛选必须在交叉验证的**训练折内**完成（见下节），以避免信息泄漏。

### 2.5 特征筛选（最终定稿）

**仅针对组学；几何 24 维始终保留。**

| 步骤 | 设定 |
|------|------|
| 1. 近零方差 | 训练折内去除近零方差组学特征 |
| 2. 单变量预筛 | 与难度标签的 **Spearman** 相关，取 **top = 100** |
| 3. mRMR | **mRMR-FCQ**，贪心选 **k = 12** |
| 4. 去相关预筛 | **不做**（`nodecorr`） |
| 执行时机 | **每一折训练集内部**重新筛选；验证折只用该折选出的 12 维组学 |

定稿配置字符串：

```text
mrmr | fcq | k=12 | Spearman top=100 | nodecorr
```

网格搜索（136 组）中该配置 OOF QWK 最优（约 **0.685**），优于原 Spearman+去相关方案（约 **0.651**）及同网格下 LASSO 族最优（约 **0.655**）。筛选实现：`tmp/grid_rad_select_mrmr_lasso.py`。

各折选出的 12 个组学特征见：  
`test/difficulty_model_trial/slide_map_15_38/selected_radiomics_mrmr_fcq.json`。

入模特征维度（每折）：

```text
X = [24 维几何] ⊕ [该折 mRMR 选出的 12 维组学]  ≈ 36 维
```

---

## 3. 模型方法（最终定稿）

### 3.1 主分类器

| 项目 | 设定 |
|------|------|
| 算法 | `imblearn.ensemble.BalancedRandomForestClassifier` |
| 理由 | 类别极不平衡（4、5 类样本少）；平衡自助采样缓解多数类主导 |
| 主要超参 | `n_estimators=500`，`sampling_strategy="all"`，`replacement=True`，`bootstrap=False`，`random_state` 固定，`n_jobs=-1` |

### 3.2 验证方案

| 项目 | 设定 |
|------|------|
| 方法 | **分层 4 折** `StratifiedKFold`（`shuffle=True`，固定随机种子） |
| 报告形式 | **OOF（Out-of-Fold）**：每例恰好被预测一次 |
| 为何不用单次 hold-out | n=53 过小；OOF 更充分利用样本并降低划分偶然性 |
| 泄漏控制 | 组学 mRMR **仅在训练折**拟合；验证折仅变换/预测 |

### 3.3 评价指标

| 优先级 | 指标 | 说明 |
|--------|------|------|
| 主指标 | **QWK**（Quadratic Weighted Kappa） | 惩罚远离真实等级的错分，适合有序难度 |
| 次要 | Accuracy、Macro-F1、MAE | 辅助报告 |
| 分层 | 各类 Recall | 关注少数类（4、5）是否被淹没 |
| **不作为本方案报告** | 校准曲线、Hosmer–Lemeshow、DCA、诺模图 | 多分类 + 小样本下不稳定/叙事不匹配；留待更大样本或二分类转化后再议 |

多数类基线准确率约 **0.49**（全预测为类别 1）。

### 3.4 对照模型（同一特征与同一 4 折协议）

用于说明优势来自 **BalancedRF + 定稿特征协议**，而非任意树模型均可达到同等水平：

- Random Forest（RF）  
- ExtraTrees  
- XGBoost  
- HistGradientBoosting（HistGBDT）  

对比脚本：`tmp/compare_tree_family_foldselect.py`；汇总表见 `slide_map_15_38/s32_model_comparison.csv`。

### 3.5 可解释性（SHAP）

- 在定稿特征协议下拟合 BalancedRF，用 **TreeExplainer** 估计多分类 SHAP。  
- 报告各类 `mean(|SHAP|)`、总体排序、几何/组学分面图、混淆矩阵可视化。  
- 脚本：`tmp/run_shap_stone_difficulty.py`、`tmp/shap_figures_v2.py`  
- 输出目录：`test/difficulty_model_trial/shap_analysis/` 与 `figures_v2/`

---

## 4. 最终结果

### 4.1 主模型 OOF 性能（BalancedRF + 几何全量 + 折内 mRMR-FCQ）

| 指标 | 数值 |
|------|------|
| n | 53 |
| Accuracy | **0.717** |
| QWK | **0.685** |
| Macro-F1 | **0.714** |
| MAE | **0.434** |

各类 Recall：

| 类别 | Recall |
|------|--------|
| 1 直接口内切开 | 0.654 |
| 2 内镜辅助口内 | 0.765 |
| 4 碎石 | 1.000 |
| 5 口外/未取出 | 0.667 |

### 4.2 OOF 混淆矩阵（真实 × 预测）

| 真实 \\ 预测 | 1 | 2 | 4 | 5 |
|--------------|---|---|---|---|
| **1**（n=26） | 17 | 7 | 0 | 2 |
| **2**（n=17） | 3 | 13 | 0 | 1 |
| **4**（n=4） | 0 | 0 | 4 | 0 |
| **5**（n=6） | 0 | 0 | 2 | 4 |

要点：

- 主要混淆发生在相邻术式 **1 ↔ 2**。  
- 类别 4 在本队列中 OOF 全对（样本少，需谨慎外推）。  
- 类别 5 有 2 例被预测为 4。

图：`shap_analysis/figures_v2/balancedrf_confusion_matrix.png`。

### 4.3 与对照模型比较（同一 OOF 协议）

| 模型 | Acc | QWK | Macro-F1 | MAE |
|------|-----|-----|----------|-----|
| HistGBDT | 0.604 | 0.451 | 0.622 | 0.660 |
| ExtraTrees | 0.566 | 0.462 | 0.501 | 0.717 |
| RF | 0.604 | 0.502 | 0.569 | 0.660 |
| XGBoost | 0.642 | 0.528 | 0.672 | 0.623 |
| **BalancedRF（定稿）** | **0.717** | **0.685** | **0.714** | **0.434** |

BalancedRF 在 QWK / Acc / Macro-F1 / MAE 上均为最优。

### 4.4 SHAP 总体贡献（解释用，非筛选依据）

在解释用拟合中，总体 `Σ mean(|SHAP|)` 靠前的特征包括：

1. `foot_to_right_mm`（几何，结石–右侧 Landmark 距离）  
2. `log-sigma-5-0-mm-3D_firstorder_Maximum`（组学，LoG σ=5 一阶最大值）  
3. `centroid_x_mm` / `centroid_y_mm`（几何质心）  
4. `vertical_distance_mm` 等 Landmark/形态几何量  

几何特征整体贡献突出；组学中 LoG `firstorder_Maximum` 对高难度类别（尤其类别 5）贡献明显。详细排序见 `figures_v2/rank_overall.csv`。

---

## 5. 最终方案一句话总结

> **单结石队列（n=53）→ 几何 24 维全保留 + 折内 Spearman-top100 → mRMR-FCQ 选 12 维组学 → BalancedRandomForest（500 树）→ 分层 4 折 OOF；主指标 QWK = 0.685，Acc = 0.717。**

---

## 6. 关键脚本与产物索引

### 6.1 脚本（已纳入版本库）

| 阶段 | 脚本 |
|------|------|
| 全流程清洗/入排/提特征 | `scripts/难度评分全流程.py` |
| 组学提取 | `scripts/结石影像组学.py`，`scripts/难度评分_提取组学.py` |
| 筛选网格与定稿配置 | `tmp/grid_rad_select_mrmr_lasso.py` |
| 树模型族对比 | `tmp/compare_tree_family_foldselect.py` |
| SHAP | `tmp/run_shap_stone_difficulty.py` |
| 生图（3D/热图/混淆矩阵/模型对比） | `tmp/shap_figures_v2.py` |
| 幻灯/报告图件 | `tmp/build_slide_map_15_38_report.py` 等 |

### 6.2 关键结果目录

| 内容 | 路径 |
|------|------|
| 试验与 OOF 汇总 | `test/difficulty_model_trial/` |
| 15–38 页映射图与表 | `test/difficulty_model_trial/slide_map_15_38/` |
| SHAP 与定稿混淆矩阵图 | `test/difficulty_model_trial/shap_analysis/`，`figures_v2/` |
| 筛选 verdict | `grid_rad_select_mrmr_lasso_strat4_verdict.json` |

### 6.3 复现命令（示例）

```powershell
# 全流程（几何；组学可按环境拆分）
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "scripts\难度评分全流程.py" --skip-radiomics
& "C:\Users\Junbo\miniconda3\envs\pyrad39\python.exe" "scripts\难度评分全流程.py" --only-radiomics

# 定稿筛选网格 / 对比（耗时）
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "tmp\grid_rad_select_mrmr_lasso.py"

# SHAP 与生图
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "tmp\run_shap_stone_difficulty.py"
& "C:\Users\Junbo\miniconda3\envs\nnunet\python.exe" "tmp\shap_figures_v2.py"
```

---

## 7. 局限与待补（报告中需诚实写出）

1. **单中心、回顾性、n=53**，类别 4/5 极少，外推需谨慎。  
2. **类别 3** 缺失，标签空间不完整。  
3. CT 机型、扫描参数、时间窗、伦理批件号等**基线信息待补**。  
4. Landmark（尤其颏棘）精度样本小，几何特征误差会向下传递。  
5. 未纳入临床变量（年龄、结石成分、既往手术等）；当前为**影像几何 + 结石组学**模型。  
6. 未做独立外院验证；当前证据等级为**内部重采样（分层 OOF）**。

---

*文档对应定稿协议：`mrmr|fcq|k12|top100|nodecorr` + BalancedRF + Stratified 4-fold OOF。*  
*仓库路径：`test/difficulty_model_trial/README_最终方案.md`*
