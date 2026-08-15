"""
===============================================================================
颌下腺结石分割模型 - Grad-CAM 可解释性可视化
===============================================================================
对训练好的 nnU-Net 3D 模型生成 Grad-CAM 类激活热力图，
可视化模型在结石/腺体/骨骼等关键解剖结构上的关注区域。

输出:
  - gradcam_stone_gland.png: 结石+腺体双通道 Grad-CAM
  - gradcam_all_classes.png: 所有前景类 Grad-CAM 全景
  - gradcam_3d_slices.png: 3D 多切片视图
  - gradcam_raw_data.npy: 原始 CAM 数据 (供后续分析)
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

# --- 中文字体 ---
_chinese_fonts = [f for f in fm.findSystemFonts()
                  if 'msyh' in f.lower() or 'simhei' in f.lower() or 'simsun' in f.lower()]
if not _chinese_fonts:
    _chinese_fonts = [f for f in fm.findSystemFonts() if 'arial unicode' in f.lower()]
if _chinese_fonts:
    plt.rcParams['font.sans-serif'] = [fm.FontProperties(fname=_chinese_fonts[0]).get_name()]
plt.rcParams['axes.unicode_minus'] = False

# --- 配置 ---
REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "nnUNet_results" / "Dataset001_XXY" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
RAW_DIR = REPO_ROOT / "nnUNet_raw" / "Dataset001_XXY"
OUTPUT_DIR = REPO_ROOT / "evaluation_results" / "gradcam"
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
    1: [255, 0, 0],      # 结石 - 红
    2: [0, 255, 0],      # 腺体 - 绿
    3: [255, 255, 0],    # 下颌骨 - 黄
    4: [255, 165, 0],    # 上颌骨 - 橙
    5: [0, 255, 255],    # 上牙列 - 青
    6: [255, 0, 255],    # 下牙列 - 品红
}

# =============================================================================
# Grad-CAM 实现
# =============================================================================
class GradCAM3D:
    """3D U-Net 的 Grad-CAM --- 对目标类别梯度反向传播，生成类激活热力图。"""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None
        self._register_encoder_hooks()

    def _register_encoder_hooks(self):
        """注册最后一层编码器卷积层的钩子。"""
        # 遍历找最后一个 Conv3d（编码器 bottleneck 前）
        target_name = None
        for name, module in reversed(list(self.model.named_modules())):
            if isinstance(module, torch.nn.Conv3d):
                if 'encoder' in name.lower() or 'conv' in name.lower():
                    target_name = name
                    break
        if target_name is None:
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, torch.nn.Conv3d):
                    target_name = name
                    break

        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        for name, module in self.model.named_modules():
            if name == target_name:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)
                print(f"  Grad-CAM hooked to: {name}")
                self.target_layer = name
                return

        raise RuntimeError("No Conv3d layer found in model")

    def generate(self, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
        """生成指定类别的 CAM 热力图。

        Args:
            input_tensor: [1, C, D, H, W]
            target_class: 目标类别索引

        Returns:
            cam: [D, H, W] 归一化热力图
        """
        self.model.zero_grad()
        output = self.model(input_tensor)

        if isinstance(output, list):
            output = output[0]  # 取最高分辨率输出

        # 对目标类求和后反向传播
        score = output[:, target_class].sum()
        score.backward()

        # 梯度平均池化作为权重
        weights = torch.mean(self.gradients, dim=(2, 3, 4), keepdim=True)  # [1, C, 1, 1, 1]
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)       # [D', H', W']
        cam = torch.relu(cam)

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy()


# =============================================================================
# 主流程
# =============================================================================
def main():
    print("=" * 70)
    print("颌下腺结石分割模型 - Grad-CAM 可解释性分析")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")

    # ---- 加载模型 ----
    print("\n[1] 加载模型...")
    from batchgenerators.utilities.file_and_folder_operations import load_json as b_load_json
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor

    model_folder = str(RESULTS_DIR)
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
    print(f"  模型加载完成, 参数量: {sum(p.numel() for p in network.parameters())/1e6:.1f}M")

    # ---- 初始化 Grad-CAM ----
    print("\n[2] 初始化 Grad-CAM...")
    gradcam = GradCAM3D(network)

    # ---- 加载数据 ----
    print("\n[3] 加载数据...")
    imgs_dir = RAW_DIR / "imagesTr"
    lbls_dir = RAW_DIR / "labelsTr"
    available_cases = []
    for f in sorted(os.listdir(imgs_dir)):
        if f.endswith("_0000.nii.gz"):
            case_id = f.replace("_0000.nii.gz", "")
            if os.path.exists(lbls_dir / f"{case_id}.nii.gz"):
                available_cases.append(case_id)

    if not available_cases:
        print("ERROR: 无可用数据")
        return

    case_id = available_cases[0]
    print(f"  分析病例: {case_id}")

    preprocessor = DefaultPreprocessor(verbose=False)
    data_npy = preprocessor.run_case(
        [str(imgs_dir / f"{case_id}_0000.nii.gz")],
        [str(lbls_dir / f"{case_id}.nii.gz")],
        plans_manager, config, dataset_json
    )

    if data_npy is None:
        print("ERROR: 预处理失败")
        return

    data = data_npy[0][0]  # [D, H, W] 预处理后的CT
    seg = data_npy[1][0]   # [D, H, W] 预处理后的标签

    print(f"  预处理后数据形状: {data.shape}, 标签形状: {seg.shape}")

    # ---- 加载模型预测结果 ----
    pred_file = REPO_ROOT / "evaluation_results" / "predictions" / f"{case_id}.nii.gz"
    pred = np.rint(nib.load(str(pred_file)).get_fdata()).astype(np.int16)
    if pred.shape != data.shape:
        min_shape = tuple(min(a, b) for a, b in zip(pred.shape, data.shape))
        pred = pred[:min_shape[0], :min_shape[1], :min_shape[2]]
        data = data[:min_shape[0], :min_shape[1], :min_shape[2]]
        seg = seg[:min_shape[0], :min_shape[1], :min_shape[2]]

    print(f"  预测形状: {pred.shape}")

    # ---- Grad-CAM 推理 ----
    print("\n[4] 生成 Grad-CAM 热力图...")
    patch_size = config.patch_size
    d, h, w = data.shape

    # 找到包含结石的区域，取中心 patch
    stone_slices = np.where(np.any(seg == 1, axis=(1, 2)))[0]
    if len(stone_slices) > 0:
        mid_d = stone_slices[len(stone_slices) // 2]
    else:
        mid_d = d // 2

    d_start = max(0, mid_d - patch_size[0] // 2)
    d_end = min(d, d_start + patch_size[0])
    if d_end - d_start < patch_size[0]:
        d_start = max(0, d - patch_size[0])
        d_end = d_start + patch_size[0]

    h_start = max(0, h // 2 - patch_size[1] // 2)
    w_start = max(0, w // 2 - patch_size[2] // 2)

    patch = data[d_start:d_end, h_start:h_start + patch_size[1], w_start:w_start + patch_size[2]]
    patch_seg = seg[d_start:d_end, h_start:h_start + patch_size[1], w_start:w_start + patch_size[2]]
    patch_pred = pred[d_start:d_end, h_start:h_start + patch_size[1], w_start:w_start + patch_size[2]]

    # 可能需要pad
    p_d = patch_size[0] - (d_end - d_start)
    p_h = patch_size[1] - patch.shape[1]
    p_w = patch_size[2] - patch.shape[2]
    if p_d > 0 or p_h > 0 or p_w > 0:
        patch = np.pad(patch, ((0, max(0, p_d)), (0, max(0, p_h)), (0, max(0, p_w))), mode='constant')
        patch_seg = np.pad(patch_seg, ((0, max(0, p_d)), (0, max(0, p_h)), (0, max(0, p_w))), mode='constant')
        patch_pred = np.pad(patch_pred, ((0, max(0, p_d)), (0, max(0, p_h)), (0, max(0, p_w))), mode='constant')

    input_tensor = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(device)

    # ---- 反向归一化 + 软窗处理 ----
    # nnU-Net CT normalization: clip to [0.5, 99.5] percentile, then z-score
    P05 = 0.0
    P995 = 2858.0
    HU_MEAN = 1093.0230712890625
    HU_STD = 572.5859375
    hu_patch = patch * HU_STD + HU_MEAN
    hu_patch = np.clip(hu_patch, P05, P995)

    WL_SOFT = 40
    WW_SOFT = 330
    lower = WL_SOFT - WW_SOFT / 2
    upper = WL_SOFT + WW_SOFT / 2
    ct_vis = np.clip(hu_patch, lower, upper)
    ct_vis = (ct_vis - lower) / (upper - lower)
    print(f"  软窗CT范围: [{ct_vis.min():.4f}, {ct_vis.max():.4f}]")

    # 对每个有效前景类生成 CAM
    active_classes = [1, 2, 3, 4, 5, 6]  # stone, gland, lower_skull, upper_skull, upper_teeth, lower_teeth
    cam_dict = {}
    for c in active_classes:
        print(f"  生成 class {c} ({CLASS_NAMES[c]}) CAM...")
        cam = gradcam.generate(input_tensor, target_class=c)
        cam_dict[c] = cam
        print(f"    CAM shape: {cam.shape}, range: [{cam.min():.4f}, {cam.max():.4f}]")

    # ---- 全图 Grad-CAM (滑动窗口拼接) ----
    # 注: 3D U-Net 是全卷积网络，理论上可接受 (102, 438, 438) 全图输入。
    # 但实际中全图激活张量在中间层可达 ~5GB/层，GPU显存不足且推理极慢。
    # 因此采用滑动窗口拼接，与 nnU-Net 推理方式一致，结果等价。
    print("\n  >>> 全图 Grad-CAM - 滑动窗口拼接 (stone + gland)...")
    import gc

    step_d = patch_size[0] // 2
    step_h = patch_size[1] // 2
    step_w = patch_size[2] // 2

    d_starts = list(range(0, d, step_d))
    h_starts = list(range(0, h, step_h))
    w_starts = list(range(0, w, step_w))
    if d_starts[-1] + patch_size[0] < d:
        d_starts.append(d - patch_size[0])
    if h_starts[-1] + patch_size[1] < h:
        h_starts.append(h - patch_size[1])
    if w_starts[-1] + patch_size[2] < w:
        w_starts.append(w - patch_size[2])

    n_patches = len(d_starts) * len(h_starts) * len(w_starts)
    print(f"    窗口网格: D={len(d_starts)} x H={len(h_starts)} x W={len(w_starts)} = {n_patches} patches")

    cam_full_stone = np.zeros((d, h, w), dtype=np.float32)
    cam_full_gland = np.zeros((d, h, w), dtype=np.float32)
    cam_count = np.zeros((d, h, w), dtype=np.float32)

    patch_idx = 0
    for ds in d_starts:
        for hs in h_starts:
            for ws in w_starts:
                de = min(ds + patch_size[0], d)
                he = min(hs + patch_size[1], h)
                we = min(ws + patch_size[2], w)

                p = data[ds:de, hs:he, ws:we].copy()
                p_d = patch_size[0] - (de - ds)
                p_h = patch_size[1] - (he - hs)
                p_w = patch_size[2] - (we - ws)
                if p_d > 0 or p_h > 0 or p_w > 0:
                    p = np.pad(p, ((0, p_d), (0, p_h), (0, p_w)), mode='constant')

                p_tensor = torch.from_numpy(p).float().unsqueeze(0).unsqueeze(0).to(device)
                model = gradcam.model
                model.zero_grad()
                output = model(p_tensor)
                if isinstance(output, list):
                    output = output[0]

                for tc in [1, 2]:
                    model.zero_grad()
                    score = output[:, tc].sum()
                    score.backward(retain_graph=(tc == 1))

                    weights = torch.mean(gradcam.gradients, dim=(2, 3, 4), keepdim=True)
                    cam = torch.sum(weights * gradcam.activations, dim=1).squeeze(0)
                    cam = torch.relu(cam)
                    cam = cam.detach().cpu().numpy()

                    cam = cam - cam.min()
                    if cam.max() > 0:
                        cam = cam / cam.max()

                    cam_placed = cam[:de - ds, :he - hs, :we - ws]
                    if tc == 1:
                        cam_full_stone[ds:de, hs:he, ws:we] += cam_placed
                    else:
                        cam_full_gland[ds:de, hs:he, ws:we] += cam_placed
                    cam_count[ds:de, hs:he, ws:we] += 1

                patch_idx += 1
                if patch_idx % 10 == 0:
                    print(f"      进度: {patch_idx}/{n_patches}")

    cam_count = np.maximum(cam_count, 1)
    cam_full_stone /= cam_count
    cam_full_gland /= cam_count

    print(f"    全图 CAM stone: [{cam_full_stone.min():.4f}, {cam_full_stone.max():.4f}]")
    print(f"    全图 CAM gland: [{cam_full_gland.min():.4f}, {cam_full_gland.max():.4f}]")

    # 保存全图 CAM
    np.savez(OUTPUT_DIR / "gradcam_full_image.npz",
             cam_full_stone=cam_full_stone, cam_full_gland=cam_full_gland,
             data_shape=data.shape)
    print("  -> gradcam_full_image.npz")

    # 保存原始 CAM 数据
    np.savez(OUTPUT_DIR / "gradcam_raw_data.npz",
             data=patch, seg=patch_seg, pred=patch_pred,
             cam_stone=cam_dict[1], cam_gland=cam_dict[2],
             cam_lower_skull=cam_dict[3], cam_upper_skull=cam_dict[4],
             cam_upper_teeth=cam_dict[5], cam_lower_teeth=cam_dict[6],
             d_start=d_start, d_end=d_end, h_start=h_start, w_start=w_start)

    # ---- 可视化 ----
    print("\n[5] 生成可视化图表...")

    # 找到有结石的中间切片
    stone_slices_patch = np.where(np.any(patch_seg == 1, axis=(1, 2)))[0]
    if len(stone_slices_patch) > 0:
        mid_slice = stone_slices_patch[len(stone_slices_patch) // 2]
    else:
        mid_slice = patch.shape[0] // 2

    def add_contours(ax, seg_slice, ct_slice):
        """在 CT 背景上叠加分割轮廓线 (结石红/腺体绿)"""
        ax.imshow(ct_slice, cmap='gray')
        for c in [1, 2]:
            cnt = seg_slice == c
            if cnt.any():
                edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
                color = np.array(CLASS_COLORS[c]) / 255
                ax.contour(edges, colors=[color], linewidths=1.5)

    def resize_cam(cam_3d, target_shape, slice_idx=None):
        """将 3D CAM 调整到 2D 目标尺寸。

        Args:
            cam_3d: [D, H, W] 3D CAM
            target_shape: (h, w) 2D 目标尺寸
            slice_idx: 要取哪个切片，None 则取中间

        Returns:
            cam_2d: [h, w] 调整后的 2D CAM
        """
        if slice_idx is None:
            slice_idx = cam_3d.shape[0] // 2
        cam_2d = cam_3d[min(slice_idx, cam_3d.shape[0] - 1)]
        if cam_2d.shape != target_shape:
            factors = (target_shape[0] / cam_2d.shape[0],
                       target_shape[1] / cam_2d.shape[1])
            cam_2d = ndimage.zoom(cam_2d, factors, order=1)
        return cam_2d

    # ---- 图1: 结石+腺体双通道 Grad-CAM (3切片) ----
    print("  -> 结石+腺体双通道 Grad-CAM...")
    slices_to_show = [max(0, mid_slice - 3), mid_slice, min(patch.shape[0] - 1, mid_slice + 3)]

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))
    for i, sl in enumerate(slices_to_show):
        ct_slice = ct_vis[sl]
        cam_s = resize_cam(cam_dict[1], ct_slice.shape, sl)
        cam_g = resize_cam(cam_dict[2], ct_slice.shape, sl)

        # CT原图
        axes[i, 0].imshow(ct_slice, cmap='gray')
        axes[i, 0].set_title(f'CT (slice {sl})', fontsize=11)
        axes[i, 0].axis('off')

        # Grad-CAM Stone
        axes[i, 1].imshow(ct_slice, cmap='gray')
        axes[i, 1].imshow(cam_s, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        axes[i, 1].set_title(f'Grad-CAM: Stone', fontsize=11)
        axes[i, 1].axis('off')

        # Grad-CAM Gland
        axes[i, 2].imshow(ct_slice, cmap='gray')
        axes[i, 2].imshow(cam_g, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        axes[i, 2].set_title(f'Grad-CAM: Gland', fontsize=11)
        axes[i, 2].axis('off')

        # GT (轮廓叠加)
        add_contours(axes[i, 3], patch_seg[sl], ct_slice)
        axes[i, 3].set_title(f'Ground Truth', fontsize=11)
        axes[i, 3].axis('off')

    plt.suptitle(f'Grad-CAM: Stone & Gland (WL=40, WW=330)\nCase: {case_id}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gradcam_stone_gland.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ---- 图2: 全部6个前景类全景 Grad-CAM ----
    print("  -> 全部前景类全景 Grad-CAM...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    ct_slice = ct_vis[mid_slice]

    for i, c in enumerate(active_classes):
        cam_c = resize_cam(cam_dict[c], ct_slice.shape, mid_slice)
        axes[i].imshow(ct_slice, cmap='gray')
        axes[i].imshow(cam_c, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        axes[i].set_title(f'{CLASS_NAMES_CN[c]} ({CLASS_NAMES[c]})', fontsize=12, fontweight='bold')
        axes[i].axis('off')

        # 标注CAM最大值
        max_val = cam_c.max()
        axes[i].text(0.02, 0.98, f'Max: {max_val:.3f}', transform=axes[i].transAxes,
                     fontsize=9, color='white', va='top',
                     bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

    plt.suptitle(f'Grad-CAM: All Foreground Classes (slice {mid_slice}, WL=40, WW=330)\nCase: {case_id}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gradcam_all_classes.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ---- 图3: 多切片 + 预测对比 + GT轮廓 ----
    print("  -> 多切片预测对比...")
    fig, axes = plt.subplots(3, 5, figsize=(22, 14))
    for i, sl in enumerate(slices_to_show):
        ct_slice = ct_vis[sl]
        cam_s = resize_cam(cam_dict[1], ct_slice.shape, sl)
        seg_slice = patch_seg[sl]
        pred_slice = patch_pred[sl]

        # CT
        axes[i, 0].imshow(ct_slice, cmap='gray')
        axes[i, 0].set_title(f'CT (slice {sl})', fontsize=10)
        axes[i, 0].axis('off')

        # Grad-CAM Stone
        axes[i, 1].imshow(ct_slice, cmap='gray')
        axes[i, 1].imshow(cam_s, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        axes[i, 1].set_title(f'CAM: Stone', fontsize=10)
        axes[i, 1].axis('off')

        # GT (轮廓叠加)
        add_contours(axes[i, 2], seg_slice, ct_slice)
        axes[i, 2].set_title(f'Ground Truth', fontsize=10)
        axes[i, 2].axis('off')

        # Prediction (轮廓叠加)
        add_contours(axes[i, 3], pred_slice, ct_slice)
        axes[i, 3].set_title(f'Prediction', fontsize=10)
        axes[i, 3].axis('off')

        # CAM + GT轮廓
        axes[i, 4].imshow(ct_slice, cmap='gray')
        axes[i, 4].imshow(cam_s, cmap='jet', alpha=0.4, vmin=0, vmax=1)
        for c in [1, 2]:
            cnt = seg_slice == c
            if cnt.any():
                edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
                color = np.array(CLASS_COLORS[c]) / 255
                axes[i, 4].contour(edges, colors=[color], linewidths=1.5)
        axes[i, 4].set_title(f'CAM + GT Contour', fontsize=10)
        axes[i, 4].axis('off')

    # 图例
    legend_patches = []
    for c in [1, 2]:  # 只显示结石和腺体
        legend_patches.append(mpatches.Patch(
            color=np.array(CLASS_COLORS[c]) / 255,
            label=f'{CLASS_NAMES_CN[c]} ({CLASS_NAMES[c]})'
        ))
    fig.legend(handles=legend_patches, loc='lower center', ncol=2, fontsize=10, frameon=True)

    plt.suptitle(f'Grad-CAM Multi-Slice Analysis (WL=40, WW=330)\nCase: {case_id}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    plt.savefig(OUTPUT_DIR / "gradcam_3d_slices.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ---- 图4: 全图滑动窗口 Grad-CAM ----
    print("  -> 全图滑动窗口 Grad-CAM...")
    # 对全图做反向归一化 + 软窗
    wl, ww = 40, 330
    l = wl - ww / 2
    u = wl + ww / 2
    hu_full = data * HU_STD + HU_MEAN
    hu_full = np.clip(hu_full, P05, P995)
    ct_full = np.clip(hu_full, l, u)
    ct_full = (ct_full - l) / (u - l)

    # 找到结石和腺体在深度方向的范围
    stone_mask = seg == 1
    gland_mask = seg == 2
    combined = stone_mask | gland_mask
    coords = np.where(combined)
    d_min, d_max = coords[0].min(), coords[0].max()
    d_pad = int((d_max - d_min) * 0.3)
    d_min = max(0, d_min - d_pad)
    d_max = min(data.shape[0], d_max + d_pad)

    # 选择代表性切片
    stone_slices_full = np.where(np.any(seg == 1, axis=(1, 2)))[0]
    if len(stone_slices_full) > 0:
        mid_sl = stone_slices_full[len(stone_slices_full) // 2]
    else:
        mid_sl = d // 2

    slices_full = [
        max(d_min, mid_sl - 3),
        mid_sl,
        min(d_max - 1, mid_sl + 3),
    ]

    fig, axes = plt.subplots(3, 5, figsize=(22, 14))
    for i, sl in enumerate(slices_full):
        ct_sl = ct_full[sl]

        # CAM 全图 (438x438)
        cam_s_sl = cam_full_stone[sl]
        cam_g_sl = cam_full_gland[sl]

        local_cam_counts = cam_count[sl]
        has_cam = local_cam_counts.max() > 0
        title_suffix = " (full FOV)" if has_cam else ""

        # CT
        axes[i, 0].imshow(ct_sl, cmap='gray')
        axes[i, 0].set_title(f'CT Soft Window (slice {sl})', fontsize=10)
        axes[i, 0].axis('off')

        # CAM Stone (全图)
        axes[i, 1].imshow(ct_sl, cmap='gray')
        axes[i, 1].imshow(cam_s_sl, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        axes[i, 1].set_title(f'CAM: Stone{title_suffix}', fontsize=10)
        axes[i, 1].axis('off')

        # CAM Gland (全图)
        axes[i, 2].imshow(ct_sl, cmap='gray')
        axes[i, 2].imshow(cam_g_sl, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        axes[i, 2].set_title(f'CAM: Gland{title_suffix}', fontsize=10)
        axes[i, 2].axis('off')

        # GT (轮廓叠加)
        add_contours(axes[i, 3], seg[sl], ct_sl)
        axes[i, 3].set_title(f'Ground Truth', fontsize=10)
        axes[i, 3].axis('off')

        # Prediction (轮廓叠加)
        add_contours(axes[i, 4], pred[sl], ct_sl)
        axes[i, 4].set_title(f'Prediction', fontsize=10)
        axes[i, 4].axis('off')

    legend_patches_fov = [
        mpatches.Patch(color=np.array(CLASS_COLORS[1]) / 255, label='Stone (结石)'),
        mpatches.Patch(color=np.array(CLASS_COLORS[2]) / 255, label='Gland (腺体)'),
    ]
    fig.legend(handles=legend_patches_fov, loc='lower center', ncol=2, fontsize=10, frameon=True)
    plt.suptitle(f'Grad-CAM: Full-FOV Sliding Window (WL=40, WW=330)\nCase: {case_id}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    plt.savefig(OUTPUT_DIR / "gradcam_full_fov.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("  -> gradcam_full_fov.png")

    # ---- 图5: 腺体+结石局部放大视图 ----
    print("  -> 腺体+结石局部放大视图...")
    # 在全图数据上找到结石和腺体的中心区域
    # 先对全图做反向归一化 + 软窗
    wl, ww = 40, 330
    l = wl - ww / 2
    u = wl + ww / 2
    hu_full = data * HU_STD + HU_MEAN
    hu_full = np.clip(hu_full, P05, P995)
    ct_full = np.clip(hu_full, l, u)
    ct_full = (ct_full - l) / (u - l)

    # 找到结石和腺体区域
    stone_mask = seg == 1
    gland_mask = seg == 2

    if stone_mask.any() and gland_mask.any():
        # 找到结石和腺体在深度方向的范围，H/W 使用全图以完整显示腺体
        combined = stone_mask | gland_mask
        coords = np.where(combined)
        d_min, d_max = coords[0].min(), coords[0].max()

        # 深度方向加边距，H/W 使用全图
        d_pad = int((d_max - d_min) * 0.3)
        d_min = max(0, d_min - d_pad)
        d_max = min(data.shape[0], d_max + d_pad)
        h_min, h_max = 0, data.shape[1]   # 全图高度
        w_min, w_max = 0, data.shape[2]   # 全图宽度

        # 裁剪
        ct_crop = ct_full[d_min:d_max, h_min:h_max, w_min:w_max]
        seg_crop = seg[d_min:d_max, h_min:h_max, w_min:w_max]
        pred_crop = pred[d_min:d_max, h_min:h_max, w_min:w_max]

        print(f"    腺体+结石裁剪区域: {ct_crop.shape}")

        # 找到有结石的中间切片
        stone_slices_crop = np.where(np.any(seg_crop == 1, axis=(1, 2)))[0]
        if len(stone_slices_crop) > 0:
            mid_sl = stone_slices_crop[len(stone_slices_crop) // 2]
        else:
            mid_sl = ct_crop.shape[0] // 2

        slices_crop = [
            max(0, mid_sl - 3),
            mid_sl,
            min(ct_crop.shape[0] - 1, mid_sl + 3),
        ]

        fig, axes = plt.subplots(3, 5, figsize=(22, 14))
        for i, sl in enumerate(slices_crop):
            ct_sl = ct_crop[sl]
            seg_sl = seg_crop[sl]
            pred_sl = pred_crop[sl]

            # 将 patch CAM 映射到全图空间
            # CAM 在 patch 空间 (d_start:d_end, h_start:h_start+192, w_start:w_start+192)
            # 创建全图尺寸的 CAM 画布，将 patch CAM 放置在正确位置
            cam_d_idx = sl + d_min - d_start
            cam_d_idx = max(0, min(cam_d_idx, cam_dict[1].shape[0] - 1))

            p_h, p_w = patch_size[1], patch_size[2]
            h_end = min(h_start + p_h, data.shape[1])
            w_end = min(w_start + p_w, data.shape[2])

            cam_s_full_size = np.zeros((data.shape[1], data.shape[2]), dtype=np.float32)
            cam_g_full_size = np.zeros((data.shape[1], data.shape[2]), dtype=np.float32)
            cam_s_full_size[h_start:h_end, w_start:w_end] = cam_dict[1][cam_d_idx, :h_end - h_start, :w_end - w_start]
            cam_g_full_size[h_start:h_end, w_start:w_end] = cam_dict[2][cam_d_idx, :h_end - h_start, :w_end - w_start]

            # 裁剪到视图区域 (全图 H/W)
            cam_s_sl = cam_s_full_size[h_min:h_max, w_min:w_max]
            cam_g_sl = cam_g_full_size[h_min:h_max, w_min:w_max]

            # CT
            axes[i, 0].imshow(ct_sl, cmap='gray')
            axes[i, 0].set_title(f'CT Soft Window (slice {sl})', fontsize=10)
            axes[i, 0].axis('off')

            # CAM Stone
            axes[i, 1].imshow(ct_sl, cmap='gray')
            axes[i, 1].imshow(cam_s_sl, cmap='hot', alpha=0.5, vmin=0, vmax=1)
            axes[i, 1].set_title(f'CAM: Stone', fontsize=10)
            axes[i, 1].axis('off')

            # CAM Gland
            axes[i, 2].imshow(ct_sl, cmap='gray')
            axes[i, 2].imshow(cam_g_sl, cmap='hot', alpha=0.5, vmin=0, vmax=1)
            axes[i, 2].set_title(f'CAM: Gland', fontsize=10)
            axes[i, 2].axis('off')

            # GT (轮廓叠加)
            add_contours(axes[i, 3], seg_sl, ct_sl)
            axes[i, 3].set_title(f'Ground Truth', fontsize=10)
            axes[i, 3].axis('off')

            # Prediction (轮廓叠加)
            add_contours(axes[i, 4], pred_sl, ct_sl)
            axes[i, 4].set_title(f'Prediction', fontsize=10)
            axes[i, 4].axis('off')

        legend_patches_zoom = [
            mpatches.Patch(color=np.array(CLASS_COLORS[1]) / 255, label='Stone (结石)'),
            mpatches.Patch(color=np.array(CLASS_COLORS[2]) / 255, label='Gland (腺体)'),
        ]
        fig.legend(handles=legend_patches_zoom, loc='lower center', ncol=2, fontsize=10, frameon=True)
        plt.suptitle(f'Grad-CAM: Stone & Gland Zoomed View (WL=40, WW=330)\nCase: {case_id}',
                     fontsize=14, fontweight='bold')
        plt.tight_layout(rect=[0, 0.04, 1, 0.97])
        plt.savefig(OUTPUT_DIR / "gradcam_stone_gland_zoomed.png", dpi=150, bbox_inches='tight')
        plt.close()
        print("  -> gradcam_stone_gland_zoomed.png")

    # ---- 图6: CAM 强度分布对比 ----
    print("  -> CAM 强度分布...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    for i, c in enumerate(active_classes):
        cam_c = cam_dict[c]
        axes[i].hist(cam_c.flatten(), bins=50, color='red', alpha=0.7, edgecolor='black')
        axes[i].axvline(x=np.mean(cam_c), color='blue', linestyle='--', linewidth=2,
                        label=f'Mean: {np.mean(cam_c):.3f}')
        axes[i].set_title(f'{CLASS_NAMES_CN[c]} ({CLASS_NAMES[c]})', fontsize=12, fontweight='bold')
        axes[i].set_xlabel('CAM Intensity')
        axes[i].set_ylabel('Frequency')
        axes[i].legend(fontsize=9)

    plt.suptitle(f'Grad-CAM Activation Distribution\nCase: {case_id}',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "gradcam_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ---- 完成 ----
    print(f"\n{'='*70}")
    print(f"Grad-CAM 分析完成! 结果保存至: {OUTPUT_DIR}")
    print(f"{'='*70}")
    print(f"\n生成的文件:")
    for f in sorted(OUTPUT_DIR.iterdir()):
        if f.is_file():
            size_kb = f.stat().st_size / 1024
            print(f"  {f.name} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()