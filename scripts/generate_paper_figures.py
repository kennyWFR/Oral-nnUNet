"""
===============================================================================
生成论文级可视化图表: 模型架构图 + 软窗CT分割可视化
===============================================================================
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import matplotlib.font_manager as fm
import nibabel as nib
import numpy as np
from matplotlib.patches import ConnectionPatch

# --- 中文字体 ---
_chinese_fonts = [f for f in fm.findSystemFonts()
                  if 'msyh' in f.lower() or 'simhei' in f.lower() or 'simsun' in f.lower()]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [fm.FontProperties(fname=_chinese_fonts[0]).get_name()]
plt.rcParams['axes.unicode_minus'] = False

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 图1: 模型架构图
# =============================================================================
print(">>> 生成模型架构图...")

fig, ax = plt.subplots(1, 1, figsize=(18, 10))
ax.set_xlim(0, 18)
ax.set_ylim(0, 10)
ax.axis('off')

# --- 颜色方案 ---
c_encoder = '#4A90D9'      # 编码器 - 蓝
c_bottleneck = '#7B68EE'    # 瓶颈 - 紫
c_decoder = '#E74C3C'       # 解码器 - 红
c_skip = '#95A5A6'          # 跳跃连接 - 灰
c_output = '#2ECC71'        # 输出 - 绿
c_text = '#2C3E50'
c_box_bg = '#F8F9FA'

# --- 编码器 (左侧) ---
encoder_stages = [
    ("Stage 1\nInput", 32, "[1,3,3]", "[1,1,1]"),
    ("Stage 2", 64, "[3,3,3]", "[1,2,2]"),
    ("Stage 3", 128, "[3,3,3]", "[2,2,2]"),
    ("Stage 4", 256, "[3,3,3]", "[2,2,2]"),
    ("Stage 5", 320, "[3,3,3]", "[2,2,2]"),
    ("Stage 6\nBottleneck", 320, "[3,3,3]", "[1,2,2]"),
]

# --- 解码器 (右侧) ---
decoder_stages = [
    ("Stage 5", 320, "[3,3,3]"),
    ("Stage 4", 256, "[3,3,3]"),
    ("Stage 3", 128, "[3,3,3]"),
    ("Stage 2", 64, "[3,3,3]"),
    ("Stage 1", 32, "[1,3,3]"),
]

def draw_box(ax, x, y, w, h, color, text, title, subtitle="", fontsize=9, title_size=11):
    """绘制一个圆角矩形块。"""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                         facecolor=color, edgecolor='white', linewidth=2, alpha=0.9)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, title, ha='center', va='center',
            fontsize=title_size, fontweight='bold', color='white')
    if subtitle:
        ax.text(x + w/2, y + h/2 - 0.35, subtitle, ha='center', va='center',
                fontsize=fontsize-1, color='white', alpha=0.9)

# 绘制编码器
enc_x = 1.5
enc_w = 2.8
enc_h = 1.1
enc_y_start = 8.0
enc_gap = 1.3

for i, (name, ch, kernel, stride) in enumerate(encoder_stages):
    y = enc_y_start - i * enc_gap
    title = f"{ch}ch"
    subtitle = f"kernel {kernel}  stride {stride}"
    draw_box(ax, enc_x, y, enc_w, enc_h, c_encoder,
             name, title, subtitle, title_size=10)

# 绘制解码器
dec_x = 13.5
dec_w = 2.8
dec_h = 1.1
dec_y_start = 1.5

for i, (name, ch, kernel) in enumerate(decoder_stages):
    y = dec_y_start + i * enc_gap
    title = f"{ch}ch"
    subtitle = f"kernel {kernel}"
    draw_box(ax, dec_x, y, dec_w, enc_h, c_decoder,
             name, title, subtitle, title_size=10)

# 跳跃连接
for i in range(5):
    enc_y = enc_y_start - i * enc_gap
    dec_y = dec_y_start + (4 - i) * enc_gap

    # 水平箭头
    ax.annotate("", xy=(dec_x, dec_y + enc_h/2), xytext=(enc_x + enc_w, enc_y + enc_h/2),
                arrowprops=dict(arrowstyle="->", color=c_skip, lw=2, alpha=0.7,
                               connectionstyle="arc3,rad=0.15"))
    # 标签
    mid_x = (enc_x + enc_w + dec_x) / 2
    ax.text(mid_x, enc_y + enc_h/2 + 0.2, "skip", ha='center', fontsize=7,
            color=c_skip, style='italic', alpha=0.7)

# 编码器间连接
for i in range(5):
    y1 = enc_y_start - i * enc_gap + enc_h/2
    y2 = enc_y_start - (i+1) * enc_gap + enc_h/2
    ax.annotate("", xy=(enc_x + enc_w/2, y2 + enc_h), xytext=(enc_x + enc_w/2, y1),
                arrowprops=dict(arrowstyle="->", color='#34495E', lw=2.5))

# 解码器间连接
for i in range(4):
    y1 = dec_y_start + i * enc_gap + enc_h/2
    y2 = dec_y_start + (i+1) * enc_gap + enc_h/2
    ax.annotate("", xy=(dec_x + dec_w/2, y2), xytext=(dec_x + dec_w/2, y1 + enc_h),
                arrowprops=dict(arrowstyle="->", color='#34495E', lw=2.5))

# 瓶颈连接
bottleneck_y = enc_y_start - 5 * enc_gap
ax.annotate("", xy=(dec_x + dec_w/2, dec_y_start + enc_h/2), xytext=(enc_x + enc_w/2, bottleneck_y + enc_h/2),
            arrowprops=dict(arrowstyle="->", color='#7F8C8D', lw=3, connectionstyle="arc3,rad=-0.1"))

# 输入
ax.text(enc_x + enc_w/2, enc_y_start + 1.3, "CT Input\n[1, 48, 192, 192]",
        ha='center', fontsize=10, fontweight='bold', color=c_text,
        bbox=dict(boxstyle='round', facecolor='#ECF0F1', edgecolor='#BDC3C7', alpha=0.9))

# 输出
output_y = dec_y_start + 4 * enc_gap + enc_h/2
ax.text(dec_x + dec_w/2, output_y - 1.0, "Segmentation\n[11, 48, 192, 192]",
        ha='center', fontsize=10, fontweight='bold', color=c_output,
        bbox=dict(boxstyle='round', facecolor='#E8F8F5', edgecolor='#1ABC9C', alpha=0.9))

# 深层监督
for i in range(5):
    dec_y = dec_y_start + i * enc_gap + enc_h/2
    ax.plot([dec_x + dec_w, dec_x + dec_w + 0.5], [dec_y, dec_y],
            color=c_output, lw=1.5, alpha=0.6)
    weight = [0.533, 0.267, 0.133, 0.067, 0.0][i]
    if weight > 0:
        ax.text(dec_x + dec_w + 0.5, dec_y, f"w={weight:.2f}",
                fontsize=6, color=c_output, alpha=0.7, va='center')

# 图例
legend_elements = [
    mpatches.Patch(color=c_encoder, alpha=0.9, label='Encoder (编码器)'),
    mpatches.Patch(color=c_decoder, alpha=0.9, label='Decoder (解码器)'),
    mpatches.Patch(color=c_skip, alpha=0.7, label='Skip Connection (跳跃连接)'),
    mpatches.Patch(color=c_output, alpha=0.9, label='Deep Supervision (深层监督)'),
]
ax.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=9, frameon=True,
          bbox_to_anchor=(0.5, -0.02))

# 标题
ax.text(9, 9.8, 'nnU-Net 3D Full Resolution Architecture', ha='center', fontsize=16, fontweight='bold')
ax.text(9, 9.3, 'PlainConvUNet | InstanceNorm3d + LeakyReLU | Deep Supervision (5 scales)',
        ha='center', fontsize=10, color='#7F8C8D', style='italic')

# 参数信息
info_text = (
    "Parameters: ~30.7M | Patch: [48,192,192] | Batch: 2\n"
    "Optimizer: SGD+Nesterov(m=0.99) | LR: 1e-2 (PolyLR)\n"
    "Loss: DC+CE (1:1) | Data Aug: 10 types"
)
ax.text(9, 0.3, info_text, ha='center', fontsize=8, fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='#F5F5F5', edgecolor='#DDD'))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "model_architecture.png", dpi=200, bbox_inches='tight')
plt.close()
print("  -> model_architecture.png")

# =============================================================================
# 图2: 软窗CT + 结石/腺体分割可视化
# =============================================================================
print(">>> 生成软窗CT可视化...")

from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from batchgenerators.utilities.file_and_folder_operations import load_json as b_load_json

RAW_DIR = REPO_ROOT / "nnUNet_raw" / "Dataset001_XXY"
RESULTS_DIR = REPO_ROOT / "nnUNet_results" / "Dataset001_XXY" / "nnUNetTrainer__nnUNetPlans__3d_fullres"

plans = b_load_json(os.path.join(str(RESULTS_DIR), "plans.json"))
dataset_json = b_load_json(os.path.join(str(RESULTS_DIR), "dataset.json"))
plans_manager = PlansManager(plans)
config = plans_manager.get_configuration("3d_fullres")

preprocessor = DefaultPreprocessor(verbose=False)
case_id = "image_1000300280"
data_npy = preprocessor.run_case(
    [str(RAW_DIR / "imagesTr" / f"{case_id}_0000.nii.gz")],
    [str(RAW_DIR / "labelsTr" / f"{case_id}.nii.gz")],
    plans_manager, config, dataset_json
)

data = data_npy[0][0]  # 预处理后的CT (已归一化)
seg = data_npy[1][0]   # 预处理后的标签

# 加载预测
pred_file = OUTPUT_DIR / "predictions" / f"{case_id}.nii.gz"
pred = np.rint(nib.load(str(pred_file)).get_fdata()).astype(np.int16)
if pred.shape != data.shape:
    min_shape = tuple(min(a, b) for a, b in zip(pred.shape, data.shape))
    pred = pred[:min_shape[0], :min_shape[1], :min_shape[2]]
    data = data[:min_shape[0], :min_shape[1], :min_shape[2]]
    seg = seg[:min_shape[0], :min_shape[1], :min_shape[2]]

# 软窗设置: 颌面部软组织窗宽窗位
WL_SOFT = 40    # 窗位 (Window Level)
WW_SOFT = 330   # 窗宽 (Window Width)

def apply_window(hu_data, wl, ww):
    """应用CT窗宽窗位到HU值数据。"""
    lower = wl - ww / 2
    upper = wl + ww / 2
    windowed = np.clip(hu_data, lower, upper)
    windowed = (windowed - lower) / (upper - lower)
    return windowed

# 反向归一化预处理后的数据，得到近似HU值（与seg/pred完美对齐，无旋转问题）
# nnU-Net CT normalization: clip to [0.5, 99.5] percentile, then z-score
# From dataset_fingerprint.json: P0.5=0, P99.5=2858, mean=1093.02, std=572.59
P05 = 0.0
P995 = 2858.0
HU_MEAN = 1093.0230712890625
HU_STD = 572.5859375

# Reverse: unclip = normalized * std + mean, then clip to [P05, P995]
hu_approx = data * HU_STD + HU_MEAN
hu_approx = np.clip(hu_approx, P05, P995)
print(f"  预处理数据 shape: {data.shape}, 归一化值范围: [{data.min():.4f}, {data.max():.4f}]")
print(f"  反向归一化后HU范围: [{hu_approx.min():.1f}, {hu_approx.max():.1f}]")

# 用近似HU值做软窗
ct_vis = apply_window(hu_approx, WL_SOFT, WW_SOFT)
print(f"  软窗后值范围: [{ct_vis.min():.4f}, {ct_vis.max():.4f}]")

# 找到含结石和腺体的切片
stone_slices = np.where(np.any(seg == 1, axis=(1, 2)))[0]
gland_slices = np.where(np.any(seg == 2, axis=(1, 2)))[0]

if len(stone_slices) > 0:
    mid_slice = stone_slices[len(stone_slices) // 2]
else:
    mid_slice = ct_vis.shape[0] // 2

# 选择5个切片展示
slices_to_show = [
    max(0, mid_slice - 6),
    max(0, mid_slice - 3),
    mid_slice,
    min(ct_vis.shape[0] - 1, mid_slice + 3),
    min(ct_vis.shape[0] - 1, mid_slice + 6),
]

CLASS_COLORS = {
    1: [255, 0, 0],      # 结石 - 红
    2: [0, 255, 0],      # 腺体 - 绿
    3: [255, 255, 0],    # 下颌骨 - 黄
}

# ---- 大图: 软窗CT + 结石/腺体分割全景 ----
fig, axes = plt.subplots(len(slices_to_show), 4, figsize=(20, 5 * len(slices_to_show)))

for i, sl in enumerate(slices_to_show):
    ct_slice = ct_vis[sl]
    seg_slice = seg[sl]
    pred_slice = pred[sl]

    # (1) 软窗CT原图
    axes[i, 0].imshow(ct_slice, cmap='gray', vmin=0, vmax=1)
    axes[i, 0].set_title(f'Soft Tissue Window CT\n(Slice {sl})', fontsize=11, fontweight='bold')
    axes[i, 0].axis('off')

    # (2) GT标注 (结石+腺体)
    gt_vis = np.zeros(ct_slice.shape + (3,), dtype=np.uint8)
    for c in [1, 2]:
        mask = seg_slice == c
        if mask.any():
            gt_vis[mask] = CLASS_COLORS[c]
    axes[i, 1].imshow(gt_vis)
    axes[i, 1].set_title(f'Ground Truth\n(Stone + Gland)', fontsize=11, fontweight='bold')
    axes[i, 1].axis('off')

    # (3) 预测结果 (结石+腺体)
    pred_vis = np.zeros(ct_slice.shape + (3,), dtype=np.uint8)
    for c in [1, 2]:
        mask = pred_slice == c
        if mask.any():
            pred_vis[mask] = CLASS_COLORS[c]
    axes[i, 2].imshow(pred_vis)
    axes[i, 2].set_title(f'Prediction\n(Stone + Gland)', fontsize=11, fontweight='bold')
    axes[i, 2].axis('off')

    # (4) 软窗CT + GT轮廓叠加
    axes[i, 3].imshow(ct_slice, cmap='gray', vmin=0, vmax=1)
    from scipy import ndimage
    for c in [1, 2]:
        cnt = seg_slice == c
        if cnt.any():
            edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
            color = np.array(CLASS_COLORS[c]) / 255
            axes[i, 3].contour(edges, colors=[color], linewidths=2.0)
    axes[i, 3].set_title(f'Soft Tissue CT\n+ GT Contours', fontsize=11, fontweight='bold')
    axes[i, 3].axis('off')

# 图例
legend_patches = [
    mpatches.Patch(color=np.array(CLASS_COLORS[1])/255, label='Stone (结石)'),
    mpatches.Patch(color=np.array(CLASS_COLORS[2])/255, label='Gland (腺体)'),
]
fig.legend(handles=legend_patches, loc='lower center', ncol=2, fontsize=12,
           frameon=True, bbox_to_anchor=(0.5, -0.01))

plt.suptitle(f'Soft Tissue Window CT: Stone & Gland Segmentation\n'
             f'Case: {case_id} | WL=40, WW=330',
             fontsize=16, fontweight='bold')
plt.tight_layout(rect=[0, 0.03, 1, 0.97])
plt.savefig(OUTPUT_DIR / "soft_tissue_ct_segmentation.png", dpi=200, bbox_inches='tight')
plt.close()
print("  -> soft_tissue_ct_segmentation.png")

# ---- 图2b: 软窗CT + 结石放大视图 ----
# 找到结石区域并放大
stone_slices_patch = []
for sl in range(ct_vis.shape[0]):
    if np.any(seg[sl] == 1):
        stone_slices_patch.append(sl)

if len(stone_slices_patch) > 0:
    stone_sl = stone_slices_patch[len(stone_slices_patch) // 2]
    seg_sl = seg[stone_sl]
    stone_coords = np.where(seg_sl == 1)

    if len(stone_coords[0]) > 0:
        cy, cx = stone_coords[0].mean(), stone_coords[1].mean()
        crop_size = 80
        y1, y2 = max(0, int(cy - crop_size)), min(seg_sl.shape[0], int(cy + crop_size))
        x1, x2 = max(0, int(cx - crop_size)), min(seg_sl.shape[1], int(cx + crop_size))

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        ct_crop = ct_vis[stone_sl, y1:y2, x1:x2]
        gt_crop = seg[stone_sl, y1:y2, x1:x2]
        pred_crop = pred[stone_sl, y1:y2, x1:x2]

        # CT放大
        axes[0].imshow(ct_crop, cmap='gray', vmin=0, vmax=1)
        axes[0].set_title(f'Soft Tissue CT (Zoomed)\nSlice {stone_sl}', fontsize=12, fontweight='bold')
        axes[0].axis('off')

        # GT
        gt_vis_z = np.zeros(ct_crop.shape + (3,), dtype=np.uint8)
        for c in [1, 2]:
            mask = gt_crop == c
            if mask.any():
                gt_vis_z[mask] = CLASS_COLORS[c]
        axes[1].imshow(gt_vis_z)
        axes[1].set_title('Ground Truth (Zoomed)', fontsize=12, fontweight='bold')
        axes[1].axis('off')

        # Prediction
        pred_vis_z = np.zeros(ct_crop.shape + (3,), dtype=np.uint8)
        for c in [1, 2]:
            mask = pred_crop == c
            if mask.any():
                pred_vis_z[mask] = CLASS_COLORS[c]
        axes[2].imshow(pred_vis_z)
        axes[2].set_title('Prediction (Zoomed)', fontsize=12, fontweight='bold')
        axes[2].axis('off')

        # CT + GT轮廓
        axes[3].imshow(ct_crop, cmap='gray', vmin=0, vmax=1)
        for c in [1, 2]:
            cnt = gt_crop == c
            if cnt.any():
                edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
                color = np.array(CLASS_COLORS[c]) / 255
                axes[3].contour(edges, colors=[color], linewidths=2.5)
        axes[3].set_title('CT + GT Contours (Zoomed)', fontsize=12, fontweight='bold')
        axes[3].axis('off')

        fig.legend(handles=legend_patches, loc='lower center', ncol=2, fontsize=12, frameon=True,
                   bbox_to_anchor=(0.5, -0.02))
        plt.suptitle(f'Stone & Gland - Zoomed View\nCase: {case_id} | WL=40, WW=330',
                     fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.04, 1, 0.95])
        plt.savefig(OUTPUT_DIR / "stone_gland_zoomed.png", dpi=200, bbox_inches='tight')
        plt.close()
        print("  -> stone_gland_zoomed.png")

# ---- 图2c: 硬窗(骨窗) vs 软窗 对比 ----
WL_BONE = 400
WW_BONE = 2000

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
ct_slice_mid = ct_vis[mid_slice]

# 软窗
ct_soft = ct_slice_mid
axes[0, 0].imshow(ct_soft, cmap='gray', vmin=0, vmax=1)
axes[0, 0].set_title('Soft Tissue Window\n(WL=40, WW=330)', fontsize=12, fontweight='bold')
axes[0, 0].axis('off')

# 软窗 + GT
axes[0, 1].imshow(ct_soft, cmap='gray', vmin=0, vmax=1)
for c in [1, 2]:
    cnt = seg[mid_slice] == c
    if cnt.any():
        edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
        axes[0, 1].contour(edges, colors=[np.array(CLASS_COLORS[c])/255], linewidths=2)
axes[0, 1].set_title('Soft Window + GT Contours', fontsize=12, fontweight='bold')
axes[0, 1].axis('off')

# 软窗 + Prediction
pred_vis_mid = np.zeros(ct_soft.shape + (3,), dtype=np.uint8)
for c in [1, 2]:
    mask = pred[mid_slice] == c
    if mask.any():
        pred_vis_mid[mask] = CLASS_COLORS[c]
axes[0, 2].imshow(pred_vis_mid)
axes[0, 2].set_title('Soft Window + Prediction', fontsize=12, fontweight='bold')
axes[0, 2].axis('off')

# 硬窗(骨窗) - 使用原始HU值
ct_hard = apply_window(hu_approx[mid_slice], WL_BONE, WW_BONE)

axes[1, 0].imshow(ct_hard, cmap='gray', vmin=0, vmax=1)
axes[1, 0].set_title('Bone Window\n(WL=400, WW=2000)', fontsize=12, fontweight='bold')
axes[1, 0].axis('off')

axes[1, 1].imshow(ct_hard, cmap='gray', vmin=0, vmax=1)
for c in [1, 2]:
    cnt = seg[mid_slice] == c
    if cnt.any():
        edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
        axes[1, 1].contour(edges, colors=[np.array(CLASS_COLORS[c])/255], linewidths=2)
axes[1, 1].set_title('Bone Window + GT Contours', fontsize=12, fontweight='bold')
axes[1, 1].axis('off')

axes[1, 2].imshow(pred_vis_mid)
axes[1, 2].set_title('Bone Window + Prediction', fontsize=12, fontweight='bold')
axes[1, 2].axis('off')

fig.legend(handles=legend_patches, loc='lower center', ncol=2, fontsize=12, frameon=True,
           bbox_to_anchor=(0.5, -0.02))
plt.suptitle(f'Window Comparison: Soft Tissue vs Bone Window\nCase: {case_id}',
             fontsize=14, fontweight='bold')
plt.tight_layout(rect=[0, 0.04, 1, 0.95])
plt.savefig(OUTPUT_DIR / "window_comparison.png", dpi=200, bbox_inches='tight')
plt.close()
print("  -> window_comparison.png")

print("\n所有图表生成完成!")