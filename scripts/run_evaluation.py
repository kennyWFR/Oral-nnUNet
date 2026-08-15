"""
===============================================================================
颌下腺结石分割模型 - 评估脚本 (自包含版本)
===============================================================================
基于 fold_0 训练指标和可用数据进行评估与可视化。
"""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 设置中文字体
_chinese_fonts = [f for f in fm.findSystemFonts() if 'msyh' in f.lower() or 'simhei' in f.lower() or 'simsun' in f.lower() or 'microsoft yahei' in f.lower()]
if not _chinese_fonts:
    _chinese_fonts = [f for f in fm.findSystemFonts() if 'arial unicode' in f.lower()]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [fm.FontProperties(fname=_chinese_fonts[0]).get_name()]
else:
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import nibabel as nib
import numpy as np
import seaborn as sns
import torch
from scipy import ndimage
from sklearn.metrics import confusion_matrix, classification_report

# --- 配置 ---
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "nnUNet_results" / "Dataset001_XXY" / "nnUNetTrainer__nnUNetPlans__3d_fullres" / "fold_0"
RAW_DIR = REPO_ROOT / "nnUNet_raw" / "Dataset001_XXY"
OUTPUT_DIR = REPO_ROOT / "evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "background", "stone", "gland", "lower_skull", "upper_skull",
    "upper_teeth", "lower_teeth", "left_ear", "left_eye", "right_ear", "right_eye"
]
CLASS_NAMES_CN = [
    "背景", "结石", "腺体", "下颌骨", "上颌骨",
    "上牙列", "下牙列", "左耳", "左眼", "右耳", "右眼"
]
CLASS_COLORS = {
    0: [0, 0, 0], 1: [255, 0, 0], 2: [0, 255, 0], 3: [255, 255, 0],
    4: [255, 165, 0], 5: [0, 255, 255], 6: [255, 0, 255],
    7: [128, 0, 128], 8: [0, 128, 128], 9: [128, 128, 0], 10: [0, 0, 255]
}

print("=" * 70)
print("颌下腺结石分割模型 - 综合评估")
print("=" * 70)

# =============================================================================
# Step 1: 加载训练指标
# =============================================================================
metrics_file = RESULTS_DIR / "training_metrics.json"
if not metrics_file.exists():
    print("ERROR: training_metrics.json not found. Run extract_training_metrics.py first.")
    sys.exit(1)

with open(metrics_file) as f:
    train_metrics = json.load(f)

print(f"\n训练指标已加载:")
print(f"  Best EMA Dice: {train_metrics['best_ema']:.4f}")
print(f"  Final Effective Mean Dice: {train_metrics['final_effective_mean_fg_dice']:.4f}")
print(f"  Training Time: {train_metrics['total_training_time_s']/3600:.1f} hours")

# =============================================================================
# Step 2: 在可用数据上运行推理和评估
# =============================================================================
print(f"\n--- Step 2: 推理与评估 ---")

# 查找可用数据
imgs_dir = RAW_DIR / "imagesTr"
lbls_dir = RAW_DIR / "labelsTr"
available_cases = []
for f in sorted(os.listdir(imgs_dir)):
    if f.endswith("_0000.nii.gz"):
        case_id = f.replace("_0000.nii.gz", "")
        if os.path.exists(lbls_dir / f"{case_id}.nii.gz"):
            available_cases.append(case_id)

print(f"可用评估样本: {available_cases}")

# 运行推理
pred_dir = OUTPUT_DIR / "predictions"
pred_dir.mkdir(exist_ok=True)

case_metrics = {}

for case_id in available_cases:
    print(f"\n处理: {case_id}")

    img_file = imgs_dir / f"{case_id}_0000.nii.gz"
    gt_file = lbls_dir / f"{case_id}.nii.gz"
    pred_file = pred_dir / f"{case_id}.nii.gz"

    # 加载数据
    print(f"  加载图像...")
    img_nib = nib.load(str(img_file))
    gt_nib = nib.load(str(gt_file))
    img = img_nib.get_fdata().astype(np.float32)
    gt = np.rint(gt_nib.get_fdata()).astype(np.int16)
    spacing = tuple(float(s) for s in img_nib.header.get_zooms()[:3])

    print(f"  图像尺寸: {img.shape}, 间距: {spacing}")

    # 加载模型并推理
    print(f"  加载模型...")
    try:
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
        from batchgenerators.utilities.file_and_folder_operations import load_json as b_load_json

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  设备: {device}")

        model_folder = str(RESULTS_DIR.parent)
        plans = b_load_json(os.path.join(model_folder, "plans.json"))
        dataset_json = b_load_json(os.path.join(model_folder, "dataset.json"))
        plans_manager = PlansManager(plans)
        config = plans_manager.get_configuration("3d_fullres")

        checkpoint = torch.load(
            os.path.join(model_folder, "fold_0", "checkpoint_final.pth"),
            map_location="cpu", weights_only=False
        )

        network = get_network_from_plans(
            config.network_arch_class_name,
            config.network_arch_init_kwargs,
            config.network_arch_init_kwargs_req_import,
            determine_num_input_channels(plans_manager, config, dataset_json),
            plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
            deep_supervision=False,
        )
        network.load_state_dict(checkpoint["network_weights"])
        network = network.to(device)
        network.eval()

        # 预处理
        print(f"  预处理...")
        preprocessor = DefaultPreprocessor(verbose=False)
        data_npy = preprocessor.run_case(
            [str(img_file)], [str(gt_file)],
            plans_manager, config, dataset_json
        )
        if data_npy is None:
            print("  ERROR: 预处理失败")
            continue

        data = data_npy[0][0]  # [D, H, W]
        ref_seg = data_npy[1][0]

        # 滑动窗口推理
        print(f"  推理中 (滑动窗口: {config.patch_size})...")
        patch_size = config.patch_size
        d, h, w = data.shape
        pred = np.zeros(data.shape, dtype=np.uint8)

        # 使用滑动窗口
        d_steps = list(range(0, d, patch_size[0] // 2))
        h_steps = list(range(0, h, patch_size[1] // 2))
        w_steps = list(range(0, w, patch_size[2] // 2))

        # 确保覆盖全图
        if d_steps and d_steps[-1] + patch_size[0] < d:
            d_steps.append(d - patch_size[0])
        if h_steps and h_steps[-1] + patch_size[1] < h:
            h_steps.append(h - patch_size[1])
        if w_steps and w_steps[-1] + patch_size[2] < w:
            w_steps.append(w - patch_size[2])

        num_patches = len(d_steps) * len(h_steps) * len(w_steps)
        print(f"  总patch数: {num_patches}")

        count_map = np.zeros(data.shape, dtype=np.float32)
        pred_prob = np.zeros((11,) + data.shape, dtype=np.float32)

        patch_idx = 0
        for ds in d_steps:
            for hs in h_steps:
                for ws in w_steps:
                    de = min(ds + patch_size[0], d)
                    he = min(hs + patch_size[1], h)
                    we = min(ws + patch_size[2], w)

                    # 可能需要pad
                    p_d = patch_size[0] - (de - ds)
                    p_h = patch_size[1] - (he - hs)
                    p_w = patch_size[2] - (we - ws)

                    patch = data[ds:de, hs:he, ws:we]
                    if p_d > 0 or p_h > 0 or p_w > 0:
                        patch = np.pad(patch, ((0, p_d), (0, p_h), (0, p_w)), mode='constant')

                    inp = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(device)
                    with torch.no_grad():
                        out = network(inp)
                    if isinstance(out, list):
                        out = out[0]
                    out = torch.softmax(out, dim=1)
                    out = out[:, :, :de-ds, :he-hs, :we-ws]
                    out_np = out.squeeze(0).cpu().numpy()

                    pred_prob[:, ds:de, hs:he, ws:we] += out_np
                    count_map[ds:de, hs:he, ws:we] += 1

                    patch_idx += 1
                    if patch_idx % 50 == 0:
                        print(f"    {patch_idx}/{num_patches}")

        # 平均并取argmax
        pred_prob /= np.maximum(count_map, 1)
        pred = np.argmax(pred_prob, axis=0).astype(np.uint8)

        # 保存预测
        pred_nib = nib.Nifti1Image(pred, img_nib.affine, img_nib.header)
        nib.save(pred_nib, str(pred_file))
        print(f"  预测已保存: {pred_file}")

        # 计算指标 (使用预处理后的ref_seg与预测比较，因预处理会裁剪)
        print(f"  计算评估指标...")
        # ref_seg 是预处理后的标签，形状与pred一致
        if ref_seg.shape != pred.shape:
            # 确保形状一致
            min_shape = tuple(min(a, b) for a, b in zip(ref_seg.shape, pred.shape))
            ref_seg = ref_seg[:min_shape[0], :min_shape[1], :min_shape[2]]
            pred = pred[:min_shape[0], :min_shape[1], :min_shape[2]]
        metrics = {}
        for c in range(11):
            gt_c = (ref_seg == c)
            pred_c = (pred == c)

            tp = int(np.sum(gt_c & pred_c))
            fp = int(np.sum(~gt_c & pred_c))
            fn = int(np.sum(gt_c & ~pred_c))

            dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

            metrics[c] = {
                "dice": dice, "iou": iou,
                "tp": tp, "fp": fp, "fn": fn,
                "n_gt_voxels": int(np.sum(gt_c)),
                "n_pred_voxels": int(np.sum(pred_c)),
            }

            if dice > 0.001:
                print(f"    {CLASS_NAMES[c]}: Dice={dice:.4f}, IoU={iou:.4f}, GT={metrics[c]['n_gt_voxels']}vox")

        case_metrics[case_id] = metrics

    except Exception as e:
        print(f"  推理失败: {e}")
        import traceback
        traceback.print_exc()
        # 如果推理失败，我们仍然可以基于训练指标做可视化
        case_metrics = {}

# 保存评估结果
if case_metrics:
    # 转换为可序列化格式
    serializable = {}
    for case_id, metrics in case_metrics.items():
        serializable[case_id] = {
            str(c): m for c, m in metrics.items()
        }
    with open(OUTPUT_DIR / "evaluation_summary.json", "w") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)
    print(f"\n评估结果已保存到 evaluation_summary.json")

# =============================================================================
# Step 3: 可视化
# =============================================================================
print(f"\n--- Step 3: 生成可视化图表 ---")

# 3.1 训练曲线
print("  3.1 训练曲线...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
epochs = train_metrics["sampled_epochs"]

axes[0, 0].plot(epochs, train_metrics["sampled_train_losses"], 'b-', alpha=0.7, linewidth=1.2)
axes[0, 0].plot(epochs, train_metrics["sampled_val_losses"], 'r-', alpha=0.7, linewidth=1.2)
axes[0, 0].set_xlabel('Epoch', fontsize=12)
axes[0, 0].set_ylabel('Loss', fontsize=12)
axes[0, 0].set_title('Training & Validation Loss', fontsize=13, fontweight='bold')
axes[0, 0].legend(['Train', 'Val'], fontsize=10)
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(epochs, train_metrics["sampled_mean_fg_dice"], 'b-', alpha=0.7, linewidth=1.2)
axes[0, 1].plot(epochs, train_metrics["sampled_ema_fg_dice"], 'r-', alpha=0.7, linewidth=1.2)
axes[0, 1].axhline(y=train_metrics["best_ema"], color='g', linestyle='--', linewidth=1.5,
                   label=f'Best EMA: {train_metrics["best_ema"]:.3f}')
axes[0, 1].set_xlabel('Epoch', fontsize=12)
axes[0, 1].set_ylabel('Dice Score', fontsize=12)
axes[0, 1].set_title('Foreground Dice Score', fontsize=13, fontweight='bold')
axes[0, 1].legend(fontsize=10)
axes[0, 1].grid(True, alpha=0.3)

active_classes = train_metrics.get("active_class_names", CLASS_NAMES[1:7])
colors = plt.cm.tab10(np.linspace(0, 1, len(active_classes)))
for i, name in enumerate(active_classes):
    key = f"sampled_dice_{name}"
    if key in train_metrics:
        axes[1, 0].plot(epochs, train_metrics[key], color=colors[i], label=name, alpha=0.7, linewidth=1.2)
axes[1, 0].set_xlabel('Epoch', fontsize=12)
axes[1, 0].set_ylabel('Dice Score', fontsize=12)
axes[1, 0].set_title('Per-Class Dice Score', fontsize=13, fontweight='bold')
axes[1, 0].legend(fontsize=9, loc='lower right')
axes[1, 0].grid(True, alpha=0.3)

poly_lrs = [0.01 * (1 - e / 1000) ** 0.9 for e in epochs]
axes[1, 1].plot(epochs, poly_lrs, 'g-', linewidth=1.5, alpha=0.7)
axes[1, 1].set_xlabel('Epoch', fontsize=12)
axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
axes[1, 1].set_title('Learning Rate Schedule (PolyLR)', fontsize=13, fontweight='bold')
axes[1, 1].set_yscale('log')
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle(
    f'nnU-Net Training Curves - Dataset001_XXY (fold 0)\n'
    f'Best EMA Dice: {train_metrics["best_ema"]:.4f} | '
    f'Final Effective Mean Dice: {train_metrics["final_effective_mean_fg_dice"]:.4f}',
    fontsize=14, fontweight='bold'
)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves.png", dpi=150, bbox_inches='tight')
plt.close()
print("   -> training_curves.png")

# 3.2 逐类Dice柱状图
print("  3.2 逐类Dice柱状图...")
fig, ax = plt.subplots(figsize=(12, 6))
final_dice = [float(train_metrics[f"sampled_dice_{name}"][-1]) for name in active_classes]
colors_bar = [np.array(CLASS_COLORS[i + 1]) / 255 for i in range(len(active_classes))]
bars = ax.bar(range(len(active_classes)), final_dice, color=colors_bar, alpha=0.85, edgecolor='black', linewidth=0.5)
ax.set_xticks(range(len(active_classes)))
ax.set_xticklabels(active_classes, fontsize=11)
ax.set_ylim(0, 1.1)
ax.set_ylabel('Dice Score', fontsize=12)
ax.set_title('Per-Class Dice Score at Final Epoch (Online Pseudo Dice)', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='y')

for bar, val in zip(bars, final_dice):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f'{val:.4f}', ha='center', fontsize=10, fontweight='bold')

# Add mean line
mean_val = np.mean(final_dice)
ax.axhline(y=mean_val, color='red', linestyle='--', linewidth=2, alpha=0.7,
           label=f'Mean: {mean_val:.4f}')
ax.legend(fontsize=10)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "per_class_dice.png", dpi=150, bbox_inches='tight')
plt.close()
print("   -> per_class_dice.png")

# 3.3 综合评估仪表板
print("  3.3 综合评估仪表板...")
fig = plt.figure(figsize=(22, 14))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)

# 损失曲线
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(epochs, train_metrics["sampled_train_losses"], 'b-', alpha=0.7, linewidth=1)
ax1.plot(epochs, train_metrics["sampled_val_losses"], 'r-', alpha=0.7, linewidth=1)
ax1.set_title('Loss Curves', fontsize=12, fontweight='bold')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss')
ax1.legend(['Train', 'Val'], fontsize=8); ax1.grid(True, alpha=0.3)

# Dice曲线
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(epochs, train_metrics["sampled_mean_fg_dice"], 'b-', alpha=0.7, linewidth=1)
ax2.plot(epochs, train_metrics["sampled_ema_fg_dice"], 'r-', alpha=0.7, linewidth=1)
ax2.axhline(y=train_metrics["best_ema"], color='g', linestyle='--')
ax2.set_title('Dice Score Progress', fontsize=12, fontweight='bold')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Dice')
ax2.legend(['Mean FG', 'EMA', f'Best: {train_metrics["best_ema"]:.3f}'], fontsize=8)
ax2.grid(True, alpha=0.3)

# 逐类Dice柱状图
ax3 = fig.add_subplot(gs[0, 2])
bars = ax3.bar(range(len(active_classes)), final_dice, color=colors_bar, alpha=0.85, edgecolor='black')
ax3.set_xticks(range(len(active_classes)))
ax3.set_xticklabels(active_classes, rotation=45, ha='right', fontsize=9)
ax3.set_ylim(0, 1.1)
ax3.set_title('Per-Class Dice (Final)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Dice Score')
for bar, val in zip(bars, final_dice):
    ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
            f'{val:.3f}', ha='center', fontsize=8)
ax3.grid(True, alpha=0.3, axis='y')

# 逐类Dice随时间变化
ax4 = fig.add_subplot(gs[1, :2])
for i, name in enumerate(active_classes):
    key = f"sampled_dice_{name}"
    if key in train_metrics:
        ax4.plot(epochs, train_metrics[key], color=colors[i], label=name, alpha=0.7, linewidth=1.2)
ax4.set_xlabel('Epoch', fontsize=12)
ax4.set_ylabel('Dice Score', fontsize=12)
ax4.set_title('Per-Class Dice Score Convergence', fontsize=13, fontweight='bold')
ax4.legend(fontsize=9, loc='lower right', ncol=2)
ax4.grid(True, alpha=0.3)

# 评估指标汇总表
ax5 = fig.add_subplot(gs[1, 2])
ax5.axis('off')
if case_metrics:
    table_data = []
    for case_id, metrics in case_metrics.items():
        for c in range(1, 11):
            m = metrics[c]
            if m["dice"] > 0.001:
                table_data.append([
                    CLASS_NAMES[c],
                    f'{m["dice"]:.4f}',
                    f'{m["iou"]:.4f}',
                    str(m["n_gt_voxels"]),
                ])
    if table_data:
        table = ax5.table(
            cellText=table_data,
            colLabels=['Class', 'Dice', 'IoU', 'GT Voxels'],
            cellLoc='center', loc='center',
            colWidths=[0.25, 0.25, 0.25, 0.25],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.3)
        ax5.set_title(f'Evaluation: {available_cases[0]}', fontsize=12, fontweight='bold')

# 训练信息汇总
ax7 = fig.add_subplot(gs[2, :2])
ax7.axis('off')

# 构建混淆矩阵样式的数值表
cm_data = []
for i, cls_i in enumerate(active_classes):
    row = []
    for j, cls_j in enumerate(active_classes):
        if i == j:
            row.append(f'{final_dice[i]:.3f}')
        else:
            row.append('-')
    cm_data.append(row)

# 训练信息
info_text = (
    f"Training Summary\n"
    f"{'─'*40}\n"
    f"Dataset: Dataset001_XXY\n"
    f"Trainer: nnUNetTrainer__nnUNetPlans__3d_fullres\n"
    f"Fold: 0 / 5-fold CV\n"
    f"Train/Val: 51 / 13 samples\n"
    f"{'─'*40}\n"
    f"Total epochs: 1000\n"
    f"Training time: {train_metrics['total_training_time_s']/3600:.1f} hours\n"
    f"{'─'*40}\n"
    f"Best EMA Dice: {train_metrics['best_ema']:.4f}\n"
    f"Final Effective Mean Dice: {train_metrics['final_effective_mean_fg_dice']:.4f}\n"
    f"{'─'*40}\n"
    f"Stone Dice: {train_metrics['sampled_dice_stone'][-1]:.4f}\n"
    f"Gland Dice: {train_metrics['sampled_dice_gland'][-1]:.4f}\n"
    f"Lower Skull Dice: {train_metrics['sampled_dice_lower_skull'][-1]:.4f}\n"
    f"Upper Skull Dice: {train_metrics['sampled_dice_upper_skull'][-1]:.4f}\n"
)
ax7.text(0.05, 0.95, info_text, transform=ax7.transAxes,
         fontsize=9, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 参数规模/架构信息
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis('off')
arch_text = (
    f"Architecture\n"
    f"{'─'*30}\n"
    f"Type: PlainConvUNet 3D\n"
    f"Stages: 6 encoder + 5 decoder\n"
    f"Channels: [32,64,128,256,320,320]\n"
    f"Params: ~8M\n"
    f"{'─'*30}\n"
    f"Norm: InstanceNorm3d\n"
    f"Activation: LeakyReLU\n"
    f"Deep Supervision: 5 scales\n"
    f"{'─'*30}\n"
    f"Patch: [48, 192, 192]\n"
    f"Batch: 2\n"
    f"Optimizer: SGD+Nesterov\n"
    f"LR: 1e-2 (PolyLR)\n"
)
ax8.text(0.05, 0.95, arch_text, transform=ax8.transAxes,
         fontsize=9, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

fig.suptitle(
    '颌下腺结石分割模型 - 综合评估报告\n'
    'Submandibular Gland Stone Segmentation - Comprehensive Evaluation',
    fontsize=16, fontweight='bold', y=0.98
)
plt.savefig(OUTPUT_DIR / "evaluation_dashboard.png", dpi=150, bbox_inches='tight')
plt.close()
print("   -> evaluation_dashboard.png")

# 3.4 分割可视化 (使用预处理后的数据)
print("  3.4 分割可视化...")
if case_metrics:
    # 重新加载数据用于可视化
    for case_id in available_cases:
        # 使用预处理后的数据
        preprocessor = DefaultPreprocessor(verbose=False)
        data_npy = preprocessor.run_case(
            [str(imgs_dir / f"{case_id}_0000.nii.gz")],
            [str(lbls_dir / f"{case_id}.nii.gz")],
            plans_manager, config, dataset_json
        )
        if data_npy is None:
            continue

        data_viz = data_npy[0][0]  # 预处理后的图像
        gt_viz = data_npy[1][0]    # 预处理后的标签
            
        # 加载预测
        pred_file = pred_dir / f"{case_id}.nii.gz"
        if not pred_file.exists():
            continue
        pred_viz = np.rint(nib.load(str(pred_file)).get_fdata()).astype(np.int16)
        
        # 确保形状一致
        if gt_viz.shape != pred_viz.shape:
            min_shape = tuple(min(a, b) for a, b in zip(gt_viz.shape, pred_viz.shape))
            gt_viz = gt_viz[:min_shape[0], :min_shape[1], :min_shape[2]]
            pred_viz = pred_viz[:min_shape[0], :min_shape[1], :min_shape[2]]
            data_viz = data_viz[:min_shape[0], :min_shape[1], :min_shape[2]]
        
        # 找到含结石的切片
        stone_slices = np.where(np.any(gt_viz == 1, axis=(1, 2)))[0]
        if len(stone_slices) == 0:
            stone_slices = [gt_viz.shape[0] // 2]

        # 选择3个切片
        mid_slice = stone_slices[len(stone_slices) // 2]
        slices_to_show = [max(0, mid_slice - 3), mid_slice, min(gt_viz.shape[0] - 1, mid_slice + 3)]

        fig, axes = plt.subplots(3, 3, figsize=(18, 18))
        for i, sl in enumerate(slices_to_show):
            # GT
            gt_vis = np.zeros(gt_viz[sl].shape + (3,), dtype=np.uint8)
            for c in [1, 2, 3, 4, 5, 6]:
                mask = gt_viz[sl] == c
                if mask.any():
                    gt_vis[mask] = CLASS_COLORS[c]
            axes[i, 0].imshow(gt_vis)
            axes[i, 0].set_title(f'Ground Truth (slice {sl})', fontsize=11)
            axes[i, 0].axis('off')

            # Pred
            pred_vis = np.zeros(pred_viz[sl].shape + (3,), dtype=np.uint8)
            for c in [1, 2, 3, 4, 5, 6]:
                mask = pred_viz[sl] == c
                if mask.any():
                    pred_vis[mask] = CLASS_COLORS[c]
            axes[i, 1].imshow(pred_vis)
            axes[i, 1].set_title(f'Prediction (slice {sl})', fontsize=11)
            axes[i, 1].axis('off')

            # Overlay
            axes[i, 2].imshow(pred_vis, alpha=0.6)
            for c in [1, 2]:
                cnt = gt_viz[sl] == c
                if cnt.any():
                    edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
                    color = np.array(CLASS_COLORS[c]) / 255
                    axes[i, 2].contour(edges, colors=[color], linewidths=1.5)
            axes[i, 2].set_title(f'Overlay (Pred + GT contour)', fontsize=11)
            axes[i, 2].axis('off')

        legend_elements = [
            plt.Rectangle((0, 0), 1, 1, color=np.array(CLASS_COLORS[c]) / 255, label=CLASS_NAMES_CN[c])
            for c in [1, 2, 3, 4, 5, 6]
        ]
        fig.legend(handles=legend_elements, loc='lower center', ncol=6, fontsize=10, frameon=True)

        plt.suptitle(f'Segmentation Results: {case_id}', fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.05, 1, 0.97])
        plt.savefig(OUTPUT_DIR / "segmentation_results.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   -> segmentation_results.png")

# 3.5 混淆矩阵
print("  3.5 混淆矩阵...")
if case_metrics:
    pred_file = pred_dir / f"{available_cases[0]}.nii.gz"
    if pred_file.exists():
        # 使用预处理后的数据获取GT和预测
        preprocessor = DefaultPreprocessor(verbose=False)
        data_npy = preprocessor.run_case(
            [str(imgs_dir / f"{available_cases[0]}_0000.nii.gz")],
            [str(lbls_dir / f"{available_cases[0]}.nii.gz")],
            plans_manager, config, dataset_json
        )
        if data_npy is not None:
            gt_cm = data_npy[1][0]
            pred_cm = np.rint(nib.load(str(pred_file)).get_fdata()).astype(np.int16)

            # 确保形状一致
            if gt_cm.shape != pred_cm.shape:
                min_shape = tuple(min(a, b) for a, b in zip(gt_cm.shape, pred_cm.shape))
                gt_cm = gt_cm[:min_shape[0], :min_shape[1], :min_shape[2]]
                pred_cm = pred_cm[:min_shape[0], :min_shape[1], :min_shape[2]]

            # 展平所有像素
            gt_flat = gt_cm.flatten()
            pred_flat = pred_cm.flatten()

            # 计算混淆矩阵
            cm = confusion_matrix(gt_flat, pred_flat, labels=range(11))
            cm_normalized = cm.astype('float64')
            row_sums = cm_normalized.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            cm_normalized = cm_normalized / row_sums

            # 保存
            np.save(OUTPUT_DIR / "confusion_matrix.npy", cm)
            np.save(OUTPUT_DIR / "confusion_matrix_normalized.npy", cm_normalized)

            # 分类报告
            report = classification_report(
                gt_flat, pred_flat,
                labels=range(11),
                target_names=CLASS_NAMES,
                zero_division=0,
                output_dict=True
            )
            with open(OUTPUT_DIR / "classification_report.json", "w") as f:
                json.dump(report, f, indent=2, ensure_ascii=False)

            # ---- 图1: 混淆矩阵 (仅有效类: 背景 + 6个前景类, 排除 ear/eye) ----
            valid_indices = [0, 1, 2, 3, 4, 5, 6]  # 排除 left_ear, left_eye, right_ear, right_eye
            valid_names = [CLASS_NAMES[i] for i in valid_indices]
            cm_valid = cm_normalized[valid_indices][:, valid_indices]

            fig, ax = plt.subplots(figsize=(10, 9))
            sns.heatmap(
                cm_valid, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=valid_names, yticklabels=valid_names,
                ax=ax, vmin=0, vmax=1,
                cbar_kws={'label': 'Normalized', 'shrink': 0.8},
                linewidths=0.5, linecolor='white',
                annot_kws={'fontsize': 9}
            )
            ax.set_title('Confusion Matrix (Normalized by Row)\n'
                         f'Case: {available_cases[0]} (ear/eye classes excluded)', fontsize=14, fontweight='bold')
            ax.set_xlabel('Predicted Label', fontsize=12)
            ax.set_ylabel('Ground Truth Label', fontsize=12)
            ax.tick_params(axis='x', rotation=45, labelsize=10)
            ax.tick_params(axis='y', rotation=0, labelsize=10)
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150, bbox_inches='tight')
            plt.close()
            print("   -> confusion_matrix.png")

            # ---- 图2: 仅前景类混淆矩阵 (6x6, 排除背景和缺失类) ----
            active_indices = [1, 2, 3, 4, 5, 6]  # stone, gland, lower_skull, upper_skull, upper_teeth, lower_teeth
            fg_cm = cm_normalized[active_indices][:, active_indices]
            fg_names = [CLASS_NAMES[i] for i in active_indices]
            fg_names_cn = [CLASS_NAMES_CN[i] for i in active_indices]

            fig, ax = plt.subplots(figsize=(9, 8))
            sns.heatmap(
                fg_cm, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=fg_names, yticklabels=fg_names,
                ax=ax, vmin=0, vmax=1,
                cbar_kws={'label': 'Normalized', 'shrink': 0.8},
                linewidths=1, linecolor='white',
                annot_kws={'fontsize': 11}
            )
            ax.set_title('Confusion Matrix (Foreground Classes Only)\n'
                         f'Case: {available_cases[0]}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Predicted Label', fontsize=12)
            ax.set_ylabel('Ground Truth Label', fontsize=12)
            ax.tick_params(axis='x', rotation=45, labelsize=10)
            ax.tick_params(axis='y', rotation=0, labelsize=10)

            # 添加中文标签
            for i, name in enumerate(fg_names_cn):
                ax.text(i + 0.5, -0.8, f'({name})', ha='center', fontsize=8,
                        transform=ax.get_xaxis_transform())
                ax.text(-0.8, i + 0.5, f'({name})', va='center', fontsize=8,
                        transform=ax.get_yaxis_transform())

            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "confusion_matrix_foreground.png", dpi=150, bbox_inches='tight')
            plt.close()
            print("   -> confusion_matrix_foreground.png")

            # ---- 图3: 混淆矩阵 + 分类报告双面板 ----
            fig, axes = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={'width_ratios': [1.2, 1]})

            # 左侧: 混淆矩阵
            sns.heatmap(
                fg_cm, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=fg_names, yticklabels=fg_names,
                ax=axes[0], vmin=0, vmax=1,
                cbar_kws={'label': 'Normalized', 'shrink': 0.8},
                linewidths=1, linecolor='white',
                annot_kws={'fontsize': 10}
            )
            axes[0].set_title('Confusion Matrix (Foreground)', fontsize=13, fontweight='bold')
            axes[0].set_xlabel('Predicted')
            axes[0].set_ylabel('Ground Truth')
            axes[0].tick_params(axis='x', rotation=45, labelsize=9)
            axes[0].tick_params(axis='y', rotation=0, labelsize=9)

            # 右侧: 分类报告表
            axes[1].axis('off')
            table_data = []
            for c in active_indices:
                name = CLASS_NAMES[c]
                r = report[name]
                table_data.append([
                    name,
                    f'{r["precision"]:.4f}',
                    f'{r["recall"]:.4f}',
                    f'{r["f1-score"]:.4f}',
                    str(r["support"]),
                ])

            # 添加汇总行
            accuracy = report.get('accuracy', 0)
            table_data.append(['---', '---', '---', '---', '---'])
            table_data.append(['accuracy', '', '', f'{accuracy:.4f}', ''])

            table = axes[1].table(
                cellText=table_data,
                colLabels=['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
                cellLoc='center', loc='center',
                colWidths=[0.2, 0.2, 0.2, 0.2, 0.2],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            table.scale(1, 1.5)

            # 高亮对角线
            for i in range(6):
                for j in range(5):
                    cell = table[(i + 1, j)]
                    if i < 6:
                        cell.set_facecolor('#f0f0f0')
                # 高亮F1列
                cell = table[(i + 1, 3)]
                cell.set_facecolor('#e8f5e9')

            axes[1].set_title('Classification Report', fontsize=13, fontweight='bold')

            plt.suptitle(
                f'Confusion Matrix & Classification Report\n'
                f'Case: {available_cases[0]} | Overall Accuracy: {accuracy:.4f}',
                fontsize=14, fontweight='bold'
            )
            plt.tight_layout(rect=[0, 0, 1, 0.95])
            plt.savefig(OUTPUT_DIR / "confusion_matrix_report.png", dpi=150, bbox_inches='tight')
            plt.close()
            print("   -> confusion_matrix_report.png")

            # ---- 输出到控制台 ----
            print(f"\n  混淆矩阵 (归一化):")
            header = "GT\\Pred"
            print(f"  {header:>12}", end="")
            for name in fg_names:
                print(f"{name:>10}", end="")
            print()
            for i, idx in enumerate(active_indices):
                print(f"  {CLASS_NAMES[idx]:>12}", end="")
                for j, jdx in enumerate(active_indices):
                    print(f"{fg_cm[i,j]:10.4f}", end="")
                print()

            print(f"\n  分类报告 (Classification Report):")
            print(f"  {'Class':>15} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
            for c in active_indices:
                name = CLASS_NAMES[c]
                r = report[name]
                print(f"  {name:>15} {r['precision']:10.4f} {r['recall']:10.4f} {r['f1-score']:10.4f} {r['support']:10}")
            print(f"  {'accuracy':>15} {'':>10} {'':>10} {accuracy:10.4f}")

# =============================================================================
# 完成
# =============================================================================
print(f"\n{'='*70}")
print(f"评估完成! 所有结果保存至: {OUTPUT_DIR}")
print(f"{'='*70}")
print(f"\n生成的文件:")
for f in sorted(OUTPUT_DIR.iterdir()):
    if f.is_file():
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name} ({size_kb:.1f} KB)")