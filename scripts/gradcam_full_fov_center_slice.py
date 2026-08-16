"""
全平面 FOV + 深度上下文 Grad-CAM（中心层写入）

策略:
  - patch = [D_ctx, H_full, W_full]（保留 3D 上下文，平面覆盖整张 CT）
  - 沿 z 滑动，每个窗口只把 CAM 的中心层写回全图
  - 输出 gradcam_full_fov_new.png

显存不足时自动降低 D_ctx；若平面仍放不下则对 H/W 分块拼接（仍取中心层）。
"""
from __future__ import annotations

import gc
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import nibabel as nib
import numpy as np
import torch
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "nnUNet_results" / "Dataset001_XXY" / "nnUNetTrainer__nnUNetPlans__3d_fullres"
RAW_DIR = REPO_ROOT / "nnUNet_raw" / "Dataset001_XXY"
OUTPUT_DIR = REPO_ROOT / "evaluation_results" / "gradcam"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_COLORS = {1: [255, 0, 0], 2: [0, 255, 0]}

_chinese_fonts = [
    f for f in fm.findSystemFonts()
    if "msyh" in f.lower() or "simhei" in f.lower() or "simsun" in f.lower()
]
if _chinese_fonts:
    plt.rcParams["font.sans-serif"] = [fm.FontProperties(fname=_chinese_fonts[0]).get_name()]
plt.rcParams["axes.unicode_minus"] = False


class GradCAM3D:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        target_name = None
        for name, module in reversed(list(self.model.named_modules())):
            if isinstance(module, torch.nn.Conv3d):
                if "encoder" in name.lower() or "conv" in name.lower():
                    target_name = name
                    break
        if target_name is None:
            for name, module in reversed(list(self.model.named_modules())):
                if isinstance(module, torch.nn.Conv3d):
                    target_name = name
                    break

        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        for name, module in self.model.named_modules():
            if name == target_name:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)
                print(f"  Grad-CAM hooked to: {name}")
                return
        raise RuntimeError("No Conv3d layer found")

    def cam_from_output(self, output: torch.Tensor, target_class: int, retain_graph: bool = False) -> np.ndarray:
        score = output[:, target_class].sum()
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=retain_graph)
        weights = torch.mean(self.gradients, dim=(2, 3, 4), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        cam = torch.relu(cam)
        cam = cam.detach().float().cpu().numpy()
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


def zoom_cam_to_shape(cam: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    if cam.shape == target_shape:
        return cam.astype(np.float32)
    factors = [t / s for t, s in zip(target_shape, cam.shape)]
    return ndimage.zoom(cam, factors, order=1).astype(np.float32)


def soft_window_ct(data: np.ndarray, hu_mean: float, hu_std: float, p05: float, p995: float,
                   wl: float = 40, ww: float = 330) -> np.ndarray:
    hu = np.clip(data * hu_std + hu_mean, p05, p995)
    lo, hi = wl - ww / 2, wl + ww / 2
    vis = np.clip(hu, lo, hi)
    return (vis - lo) / (hi - lo)


def add_contours(ax, seg_slice, ct_slice):
    ax.imshow(ct_slice, cmap="gray")
    for c, color in CLASS_COLORS.items():
        cnt = seg_slice == c
        if cnt.any():
            edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
            ax.contour(edges, colors=[np.array(color) / 255], linewidths=1.5)


@torch.no_grad()
def _noop():
    pass


# PlainConvUNet strides → D 下采样×8，H/W 下采样×32
DIV_D, DIV_HW = 8, 32


def ceil_divisible(x: int, div: int) -> int:
    return int(np.ceil(x / div) * div)


def pad_dhw(vol: np.ndarray, target_dhw: tuple[int, int, int]) -> np.ndarray:
    d, h, w = vol.shape
    td, th, tw = target_dhw
    return np.pad(
        vol,
        ((0, max(0, td - d)), (0, max(0, th - h)), (0, max(0, tw - w))),
        mode="constant",
    )


def probe_shape(model, device, shape_dhw: tuple[int, int, int]) -> bool:
    """试跑一次 forward+backward，判断该输入尺寸是否装得下。"""
    d, h, w = shape_dhw
    assert d % DIV_D == 0 and h % DIV_HW == 0 and w % DIV_HW == 0, shape_dhw
    try:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        x = torch.zeros(1, 1, d, h, w, device=device, dtype=torch.float32)
        model.zero_grad(set_to_none=True)
        y = model(x)
        if isinstance(y, list):
            y = y[0]
        y[:, 1].sum().backward()
        model.zero_grad(set_to_none=True)
        del x, y
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return True
    except Exception as e:
        msg = str(e).lower()
        model.zero_grad(set_to_none=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if any(k in msg for k in ("out of memory", "cuda", "sizes of tensors must match")):
            return False
        raise


def choose_input_geometry(model, device, train_patch, vol_shape):
    """优先全平面 FOV（pad 到可整除），尽量大的深度上下文。"""
    d_vol, h_vol, w_vol = vol_shape
    d_train = ceil_divisible(int(train_patch[0]), DIV_D)

    # 全平面目标：438 → 448
    full_plane = ceil_divisible(max(h_vol, w_vol), DIV_HW)
    candidates_d = []
    for d in [d_train, 32, 24, 16, 8]:
        d = ceil_divisible(d, DIV_D)
        if d not in candidates_d and d >= DIV_D:
            candidates_d.append(d)

    plane_sizes = [full_plane]
    for s in [384, 352, 320, 288, 256, 224, 192]:
        s = ceil_divisible(s, DIV_HW)
        if s < full_plane and s not in plane_sizes:
            plane_sizes.append(s)

    # 12GB 上从大尺寸开探会直接把进程打死（来不及抛 OOM）。
    # 按体素数设预算，并在每个平面上从小 D 往上试，取能跑的最大 D。
    train_voxels = max(1, d_train * 192 * 192)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if device.type == "cuda" else 24.0
    max_voxels = int(train_voxels * max(1.2, vram_gb / 8.0))
    print(f"  探测可运行的 [D_ctx, H, W] (已对齐下采样整除约束, voxel预算={max_voxels}) ...")
    for plane in plane_sizes:
        best = None
        for d_ctx in sorted(candidates_d):
            shape = (d_ctx, plane, plane)
            if d_ctx * plane * plane > max_voxels:
                print(f"    skip {shape}: 超过体素预算", flush=True)
                continue
            print(f"    try {shape} ...", flush=True)
            ok = probe_shape(model, device, shape)
            mem = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0
            print(f"    try {shape}: {'OK' if ok else 'FAIL'} (peak ~{mem:.2f} GB)", flush=True)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()
            if ok:
                best = {
                    "d_ctx": d_ctx,
                    "ph": plane,
                    "pw": plane,
                    "full_plane": plane >= h_vol and plane >= w_vol,
                    "vol_h": h_vol,
                    "vol_w": w_vol,
                }
            elif best is not None:
                break
        if best is not None:
            return best
    raise RuntimeError("无法找到可运行的 Grad-CAM 输入尺寸，请减小体积或换更大显存 GPU")


def extract_depth_window(vol: np.ndarray, z_center: int, d_ctx: int) -> tuple[np.ndarray, int]:
    """取出以 z_center 为中心的深度窗，不足则 pad。返回 (patch, center_index_in_patch)。"""
    d, h, w = vol.shape
    half = d_ctx // 2
    z0 = z_center - half
    z1 = z0 + d_ctx
    pad_before = max(0, -z0)
    pad_after = max(0, z1 - d)
    z0c, z1c = max(0, z0), min(d, z1)
    chunk = vol[z0c:z1c]
    if pad_before or pad_after:
        chunk = np.pad(chunk, ((pad_before, pad_after), (0, 0), (0, 0)), mode="constant")
    center_in_patch = z_center - z0  # = half when no clamp issues; with pad still correct
    # When z0 was negative, center_in_patch = z_center - z0 = z_center + pad_before
    center_in_patch = int(np.clip(center_in_patch, 0, d_ctx - 1))
    return chunk, center_in_patch


def plane_starts(length: int, patch: int, step: int) -> list[int]:
    if patch >= length:
        return [0]
    starts = list(range(0, length - patch + 1, step))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts


def compute_full_fov_center_slice_cam(
    model,
    gradcam: GradCAM3D,
    data: np.ndarray,
    geom: dict,
    device,
    z_list: list[int] | None = None,
    step_z: int = 1,
):
    d, h, w = data.shape
    d_ctx, ph, pw = geom["d_ctx"], geom["ph"], geom["pw"]
    step_h = max(1, ph // 2) if ph < h else ph
    step_w = max(1, pw // 2) if pw < w else pw
    h_starts = plane_starts(h, min(ph, h), step_h)
    w_starts = plane_starts(w, min(pw, w), step_w)
    # 全平面 pad 模式：一次覆盖整幅（输入 pad 到网络可整除尺寸）
    if geom.get("full_plane", False):
        h_starts, w_starts = [0], [0]

    if z_list is None:
        z_list = list(range(0, d, step_z))

    cam_stone = np.zeros((d, h, w), dtype=np.float32)
    cam_gland = np.zeros((d, h, w), dtype=np.float32)
    cam_count = np.zeros((d, h, w), dtype=np.float32)

    n_total = len(z_list) * len(h_starts) * len(w_starts)
    print(f"  几何: D_ctx={d_ctx}, plane_in={ph}x{pw}, vol={h}x{w}, z={len(z_list)}, "
          f"tiles={len(h_starts)}x{len(w_starts)}, total_fw={n_total}")

    done = 0
    for z in z_list:
        depth_chunk, center_idx = extract_depth_window(data, z, d_ctx)
        for hs in h_starts:
            for ws in w_starts:
                if geom.get("full_plane", False):
                    patch = depth_chunk  # [d_ctx, h, w]
                    patch = pad_dhw(patch, (d_ctx, ph, pw))
                    valid_h, valid_w = h, w
                    hs, ws = 0, 0
                else:
                    he, we = min(hs + ph, h), min(ws + pw, w)
                    patch = depth_chunk[:, hs:he, ws:we]
                    valid_h, valid_w = patch.shape[1], patch.shape[2]
                    patch = pad_dhw(patch, (d_ctx, ph, pw))

                x = torch.from_numpy(np.ascontiguousarray(patch)).float().unsqueeze(0).unsqueeze(0).to(device)
                model.zero_grad(set_to_none=True)
                out = model(x)
                if isinstance(out, list):
                    out = out[0]

                for tc, dest in ((1, cam_stone), (2, cam_gland)):
                    cam = gradcam.cam_from_output(out, tc, retain_graph=(tc == 1))
                    cam = zoom_cam_to_shape(cam, (d_ctx, ph, pw))
                    center_2d = cam[center_idx, :valid_h, :valid_w]
                    dest[z, hs:hs + valid_h, ws:ws + valid_w] += center_2d
                    if tc == 2:
                        cam_count[z, hs:hs + valid_h, ws:ws + valid_w] += 1

                del x, out
                gradcam.activations = None
                gradcam.gradients = None
                done += 1
                if done % 5 == 0 or done == n_total:
                    print(f"    进度 {done}/{n_total}", flush=True)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cam_count = np.maximum(cam_count, 1.0)
    cam_stone /= cam_count
    cam_gland /= cam_count
    for arr in (cam_stone, cam_gland):
        m = arr.max()
        if m > 0:
            arr /= m
    return cam_stone, cam_gland, cam_count


def main():
    print("=" * 70)
    print("Grad-CAM Full-FOV (depth context + center-slice write)")
    print("=" * 70)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, VRAM={props.total_memory/1024**3:.1f} GB")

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
    train_patch = tuple(int(x) for x in config.patch_size)
    print(f"训练 patch_size: {train_patch}")

    ckpt_final = os.path.join(model_folder, "fold_0", "checkpoint_final.pth")
    ckpt_best = os.path.join(model_folder, "fold_0", "checkpoint_best.pth")
    ckpt_path = ckpt_final if os.path.isfile(ckpt_final) else ckpt_best
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"未找到权重: {ckpt_final} 或 {ckpt_best}")
    print(f"权重: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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

    # 选病例（与原脚本一致：第一个有标签的）
    imgs_dir = RAW_DIR / "imagesTr"
    lbls_dir = RAW_DIR / "labelsTr"
    case_id = None
    for f in sorted(os.listdir(imgs_dir)):
        if f.endswith("_0000.nii.gz"):
            cid = f.replace("_0000.nii.gz", "")
            if (lbls_dir / f"{cid}.nii.gz").exists():
                case_id = cid
                break
    if case_id is None:
        raise RuntimeError("无可用病例")
    print(f"病例: {case_id}")

    preprocessor = DefaultPreprocessor(verbose=False)
    data_npy = preprocessor.run_case(
        [str(imgs_dir / f"{case_id}_0000.nii.gz")],
        [str(lbls_dir / f"{case_id}.nii.gz")],
        plans_manager, config, dataset_json,
    )
    data = data_npy[0][0]
    seg = data_npy[1][0]
    print(f"体积: {data.shape}")

    pred_file = REPO_ROOT / "evaluation_results" / "predictions" / f"{case_id}.nii.gz"
    pred = np.rint(nib.load(str(pred_file)).get_fdata()).astype(np.int16)
    if pred.shape != data.shape:
        # 预测在原始影像空间 (常为 X,Y,Z)，预处理体积是 (Z,Y,X) 且已重采样，不能按轴裁切。
        pred_zyx = np.transpose(pred, (2, 1, 0)) if pred.shape[2] == data.shape[0] else pred
        if pred_zyx.shape != data.shape:
            factors = [t / s for t, s in zip(data.shape, pred_zyx.shape)]
            pred = np.rint(ndimage.zoom(pred_zyx, factors, order=0)).astype(np.int16)
        else:
            pred = pred_zyx.astype(np.int16)
        print(f"预测已对齐到预处理空间: {pred.shape}")

    geom = choose_input_geometry(network, device, train_patch, data.shape)
    print(f"采用几何: {geom}")

    gradcam = GradCAM3D(network)

    # 为节省时间/显存：在结石相关层附近密采样，其余层稀疏采样，仍覆盖全长
    d = data.shape[0]
    stone_slices = np.where(np.any(seg == 1, axis=(1, 2)))[0]
    if len(stone_slices):
        mid = int(stone_slices[len(stone_slices) // 2])
        z_focus = set(range(max(0, mid - 8), min(d, mid + 9)))
    else:
        mid = d // 2
        z_focus = set(range(max(0, mid - 8), min(d, mid + 9)))
    z_list = sorted(set(range(0, d, max(1, geom["d_ctx"] // 2))) | z_focus)

    cam_stone, cam_gland, cam_count = compute_full_fov_center_slice_cam(
        network, gradcam, data, geom, device, z_list=z_list,
    )

    np.savez_compressed(
        OUTPUT_DIR / "gradcam_full_fov_new.npz",
        cam_stone=cam_stone, cam_gland=cam_gland, cam_count=cam_count,
        geom=np.array([geom["d_ctx"], geom["ph"], geom["pw"]]),
        case_id=case_id,
    )

    # 可视化（与旧图同布局）
    P05, P995 = 0.0, 2858.0
    HU_MEAN, HU_STD = 1093.0230712890625, 572.5859375
    ct_full = soft_window_ct(data, HU_MEAN, HU_STD, P05, P995)

    combined = (seg == 1) | (seg == 2)
    coords = np.where(combined)
    d_min, d_max = int(coords[0].min()), int(coords[0].max())
    pad = int((d_max - d_min) * 0.3)
    d_min, d_max = max(0, d_min - pad), min(d, d_max + pad)
    if len(stone_slices):
        mid_sl = int(stone_slices[len(stone_slices) // 2])
    else:
        mid_sl = d // 2
    slices_full = [max(d_min, mid_sl - 3), mid_sl, min(d_max - 1, mid_sl + 3)]

    fig, axes = plt.subplots(3, 5, figsize=(22, 14))
    for i, sl in enumerate(slices_full):
        ct_sl = ct_full[sl]
        axes[i, 0].imshow(ct_sl, cmap="gray")
        axes[i, 0].set_title(f"CT Soft Window (slice {sl})", fontsize=10)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(ct_sl, cmap="gray")
        axes[i, 1].imshow(cam_stone[sl], cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[i, 1].set_title("CAM: Stone (center-slice FOV)", fontsize=10)
        axes[i, 1].axis("off")

        axes[i, 2].imshow(ct_sl, cmap="gray")
        axes[i, 2].imshow(cam_gland[sl], cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[i, 2].set_title("CAM: Gland (center-slice FOV)", fontsize=10)
        axes[i, 2].axis("off")

        add_contours(axes[i, 3], seg[sl], ct_sl)
        axes[i, 3].set_title("Ground Truth", fontsize=10)
        axes[i, 3].axis("off")

        add_contours(axes[i, 4], pred[sl], ct_sl)
        axes[i, 4].set_title("Prediction", fontsize=10)
        axes[i, 4].axis("off")

    fig.legend(
        handles=[
            mpatches.Patch(color=np.array(CLASS_COLORS[1]) / 255, label="Stone (结石)"),
            mpatches.Patch(color=np.array(CLASS_COLORS[2]) / 255, label="Gland (腺体)"),
        ],
        loc="lower center", ncol=2, fontsize=10, frameon=True,
    )
    mode = "full-plane" if geom["ph"] >= data.shape[1] and geom["pw"] >= data.shape[2] else f"tiled-plane {geom['ph']}x{geom['pw']}"
    plt.suptitle(
        f"Grad-CAM: Depth-Context Center-Slice FOV ({mode}, D_ctx={geom['d_ctx']}, WL=40, WW=330)\n"
        f"Case: {case_id}",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    out_png = OUTPUT_DIR / "gradcam_full_fov_new.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {out_png}")

    # 清理
    del network, gradcam
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
