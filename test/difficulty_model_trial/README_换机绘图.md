# 换机绘图：需要带上的文件

本目录用于在另一台电脑上重画 **Macro-F1 / Micro-F1 / QWK / Kappa** 以及 **校准曲线 / DCA**。  
不需要 CT（`.nii.gz`）、分割掩膜或 nnU-Net 权重。

## 1. 换机最低集（只改图、不重训）

| 用途 | 路径 |
| --- | --- |
| 三种特征 × 五模型指标 | `exp_geo_rad_hybrid/all_experiments_metrics.csv` |
| 各方案训练/OOF 明细 | `exp_geo_rad_hybrid/{geo_only,rad_only,geo_rad}_{train_metrics,test_oof_metrics}.csv` |
| 病例级 OOF 预测 | `exp_geo_rad_hybrid/{mode}_oof_predictions.csv` |
| 高难度风险（DCA/校准） | `exp_geo_rad_hybrid/{mode}_oof_high_risk.csv`（`p_high = P(4)+P(5)`） |
| 作图脚本 | `tmp/run_feature_mode_model_sweep.py`、`tmp/plot_best3_calib_dca.py` |

```text
# F1 / QWK 柱状图、折线、表格（读 CSV，不重训）
python tmp/run_feature_mode_model_sweep.py --plots-only

# 最优三方案表 + 校准 + DCA（读 CSV，不重训）
python tmp/plot_best3_calib_dca.py --from-csv
```

`--from-csv` 只需 `pandas / numpy / matplotlib / scipy / scikit-learn`。  
`--plots-only` 会 import 完整建模依赖（`imbalanced-learn`、`xgboost`）；若另一台电脑没有这些包，可直接改 `all_experiments_metrics.csv` 自行出图。

## 2. 完整重跑实验（仍不需要 nii / 权重）

| 用途 | 路径 |
| --- | --- |
| 难度标签（80 例） | `asset/难度评分` |
| 入模几何 24 维（n=53） | `scored_single_stone_geometry.csv` |
| 入模组学（n=53） | `scored_single_stone_radiomics.csv` |
| 入模名单 | `single_stone_with_difficulty.csv` |
| 协议说明 | `readme.md`（仓库根目录）与本目录 `README_最终方案.md` |

```text
python tmp/run_feature_mode_model_sweep.py
python tmp/plot_best3_calib_dca.py
```

入模规则：单结石 ∩ 组学提取成功 ∩ 有难度标签 → **n=53**（1/2/4/5 = 26/17/4/6，无难度 3）。难度 4 仅 4 例，分层 5 折做不成，脚本会改用分层 4 折 OOF。

## 3. 本目录其余文件

- 早期对照实验的 OOF / 混淆矩阵 / 筛选 JSON：根目录下各 `compare_*`、`cascade_*`、`grid_*` CSV/JSON  
- SHAP 与混淆矩阵图：`shap_analysis/`  
- 幻灯片映射图：`slide_map_15_38/`、`ppt_assets/`

这些都不是重画 F1/DCA 的硬依赖，但属于分析结果明细，已一并纳入 git。

## 4. 明确不上传

- `nnUNet_raw/`、`nnUNet_preprocessed/` 中的 `.nii.gz`  
- `nnUNet_results/` 权重（`.pth` / `.ckpt`）  
- 任何超过 git 单文件限制的体数据或压缩包
