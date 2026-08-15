"""Quickly regenerate confusion matrix without inference."""
import json, os, numpy as np, nibabel as nib
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm

_chinese_fonts = [f for f in fm.findSystemFonts() if 'msyh' in f.lower() or 'simhei' in f.lower() or 'simsun' in f.lower()]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [fm.FontProperties(fname=_chinese_fonts[0]).get_name()]
plt.rcParams['axes.unicode_minus'] = False

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["background","stone","gland","lower_skull","upper_skull","upper_teeth","lower_teeth",
               "left_ear","left_eye","right_ear","right_eye"]
CLASS_NAMES_CN = ["背景","结石","腺体","下颌骨","上颌骨","上牙列","下牙列","左耳","左眼","右耳","右眼"]

from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from batchgenerators.utilities.file_and_folder_operations import load_json as b_load_json

RAW_DIR = REPO_ROOT / "nnUNet_raw" / "Dataset001_XXY"
RESULTS_DIR = REPO_ROOT / "nnUNet_results" / "Dataset001_XXY" / "nnUNetTrainer__nnUNetPlans__3d_fullres"

model_folder = str(RESULTS_DIR)
plans = b_load_json(os.path.join(model_folder, "plans.json"))
dataset_json = b_load_json(os.path.join(model_folder, "dataset.json"))
plans_manager = PlansManager(plans)
config = plans_manager.get_configuration("3d_fullres")

preprocessor = DefaultPreprocessor(verbose=False)
case_id = "image_1000300280"
data_npy = preprocessor.run_case(
    [str(RAW_DIR / "imagesTr" / f"{case_id}_0000.nii.gz")],
    [str(RAW_DIR / "labelsTr" / f"{case_id}.nii.gz")],
    plans_manager, config, dataset_json
)

gt_cm = data_npy[1][0]
pred_file = REPO_ROOT / "evaluation_results" / "predictions" / f"{case_id}.nii.gz"
pred_cm = np.rint(nib.load(str(pred_file)).get_fdata()).astype(np.int16)

if gt_cm.shape != pred_cm.shape:
    min_shape = tuple(min(a, b) for a, b in zip(gt_cm.shape, pred_cm.shape))
    gt_cm = gt_cm[:min_shape[0], :min_shape[1], :min_shape[2]]
    pred_cm = pred_cm[:min_shape[0], :min_shape[1], :min_shape[2]]

gt_flat = gt_cm.flatten()
pred_flat = pred_cm.flatten()

cm = confusion_matrix(gt_flat, pred_flat, labels=range(11))
cm_normalized = cm.astype('float64')
row_sums = cm_normalized.sum(axis=1, keepdims=True)
row_sums[row_sums == 0] = 1
cm_normalized = cm_normalized / row_sums

# ---- 图1: 仅有效类 (排除 ear/eye) ----
valid_indices = [0, 1, 2, 3, 4, 5, 6]
valid_names = [CLASS_NAMES[i] for i in valid_indices]
cm_valid = cm_normalized[valid_indices][:, valid_indices]

fig, ax = plt.subplots(figsize=(10, 9))
sns.heatmap(cm_valid, annot=True, fmt='.3f', cmap='Blues',
            xticklabels=valid_names, yticklabels=valid_names,
            ax=ax, vmin=0, vmax=1, cbar_kws={'label': 'Normalized', 'shrink': 0.8},
            linewidths=0.5, linecolor='white', annot_kws={'fontsize': 9})
ax.set_title(f'Confusion Matrix (Normalized)\nCase: {case_id} (ear/eye excluded)',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('Ground Truth Label', fontsize=12)
ax.tick_params(axis='x', rotation=45, labelsize=10)
ax.tick_params(axis='y', rotation=0, labelsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches='tight')
plt.close()
print(" -> confusion_matrix.png (updated)")

# ---- 图2: 仅前景类 ----
fg_indices = [1, 2, 3, 4, 5, 6]
fg_cm = cm_normalized[fg_indices][:, fg_indices]
fg_names = [CLASS_NAMES[i] for i in fg_indices]

fig, ax = plt.subplots(figsize=(9, 8))
sns.heatmap(fg_cm, annot=True, fmt='.3f', cmap='YlOrRd',
            xticklabels=fg_names, yticklabels=fg_names,
            ax=ax, vmin=0, vmax=1, cbar_kws={'label': 'Normalized', 'shrink': 0.8},
            linewidths=1, linecolor='white', annot_kws={'fontsize': 11})
ax.set_title(f'Confusion Matrix (Foreground Only)\nCase: {case_id}',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('Ground Truth')
ax.tick_params(axis='x', rotation=45, labelsize=10)
ax.tick_params(axis='y', rotation=0, labelsize=10)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "confusion_matrix_foreground.png", dpi=150, bbox_inches='tight')
plt.close()
print(" -> confusion_matrix_foreground.png (updated)")

print("\n混淆矩阵更新完成 (已排除 ear/eye 类)")