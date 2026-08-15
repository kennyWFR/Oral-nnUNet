"""
===============================================================================
颌下腺结石分割模型 - 综合评估工具 (Model Evaluation Suite)
===============================================================================

功能:
  1. 模型推理 (validation set inference)
  2. 评估指标计算 (Dice, IoU, Sensitivity, Specificity, Hausdorff Distance)
  3. 混淆矩阵 (Confusion Matrix)
  4. 模型可解释性 (Grad-CAM, Guided Backpropagation)
  5. 训练曲线可视化
  6. 逐类统计分析

用法:
  python scripts/evaluate_model.py                      # 完整评估
  python scripts/evaluate_model.py --skip-inference     # 跳过推理，仅评估已有预测
  python scripts/evaluate_model.py --skip-interpretability  # 跳过可解释性分析
  python scripts/evaluate_model.py --case_id image_13   # 仅评估单个病例
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import nibabel as nib
import numpy as np
import seaborn as sns
import torch
from scipy import ndimage
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

# nnU-Net imports
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from nnunetv2.utilities.file_path_utilities import get_output_folder
from batchgenerators.utilities.file_and_folder_operations import (
    join, load_json, save_json, subfiles, isfile, maybe_mkdir_p
)

# =============================================================================
# 配置
# =============================================================================
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = "Dataset001_XXY"
CONFIGURATION = "3d_fullres"
TRAINER_NAME = "nnUNetTrainer__nnUNetPlans__3d_fullres"

RAW_DIR = REPO_ROOT / "nnUNet_raw" / DATASET_NAME
RESULTS_DIR = REPO_ROOT / "nnUNet_results" / DATASET_NAME / TRAINER_NAME
PREPROCESSED_DIR = REPO_ROOT / "nnUNet_preprocessed" / DATASET_NAME
EVAL_OUTPUT_DIR = REPO_ROOT / "evaluation_results"

CLASS_NAMES = [
    "background", "stone", "gland", "lower_skull", "upper_skull",
    "upper_teeth", "lower_teeth", "left_ear", "left_eye", "right_ear", "right_eye"
]

CLASS_NAMES_CN = [
    "背景", "结石", "腺体", "下颌骨", "上颌骨",
    "上牙列", "下牙列", "左耳", "左眼", "右耳", "右眼"
]

# 颜色映射 (用于可视化)
CLASS_COLORS = {
    0: [0, 0, 0],        # 背景 - 黑
    1: [255, 0, 0],      # 结石 - 红
    2: [0, 255, 0],      # 腺体 - 绿
    3: [255, 255, 0],    # 下颌骨 - 黄
    4: [255, 165, 0],    # 上颌骨 - 橙
    5: [0, 255, 255],    # 上牙列 - 青
    6: [255, 0, 255],    # 下牙列 - 品红
    7: [128, 0, 128],    # 左耳 - 紫
    8: [0, 128, 128],    # 左眼 - 蓝绿
    9: [128, 128, 0],    # 右耳 - 橄榄
    10: [0, 0, 255],     # 右眼 - 蓝
}


# =============================================================================
# 1. 模型推理
# =============================================================================
def run_inference(
    model_folder: str,
    raw_data_dir: str,
    output_dir: str,
    folds: tuple = (0,),
    checkpoint_name: str = "checkpoint_final.pth",
    device: str = "cuda",
) -> str:
    """使用训练好的nnU-Net模型对验证集进行推理。"""
    print(f"\n{'='*70}")
    print(f"Step 1: 模型推理 (Inference)")
    print(f"{'='*70}")

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=torch.device(device),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )

    predictor.initialize_from_trained_model_folder(
        model_training_output_dir=model_folder,
        use_folds=folds,
        checkpoint_name=checkpoint_name,
    )

    # 获取验证集case列表
    splits = load_json(str(PREPROCESSED_DIR / "splits_final.json"))
    fold = folds[0]
    val_keys = splits[fold]['val']
    print(f"Fold {fold} 验证集: {len(val_keys)} 个样本")

    # 准备输入文件列表
    input_files = [
        [str(RAW_DIR / "imagesTr" / f"{key}_0000.nii.gz")] for key in val_keys
    ]

    # 运行推理
    maybe_mkdir_p(output_dir)
    predictor.predict_from_files(
        list_of_lists_or_source_folder=input_files,
        output_folder_or_list_of_truncated_output_files=output_dir,
        save_probabilities=False,
        overwrite=True,
        num_processes_preprocessing=3,
        num_processes_segmentation_export=3,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0,
    )

    print(f"推理完成，预测结果保存至: {output_dir}")
    return output_dir


# =============================================================================
# 2. 评估指标计算
# =============================================================================
def compute_metrics_per_case(
    gt_file: str, pred_file: str, num_classes: int = 11
) -> Dict:
    """计算单个病例的所有评估指标。"""
    gt_img = nib.load(gt_file)
    pred_img = nib.load(pred_file)

    gt = np.rint(gt_img.get_fdata()).astype(np.int16)
    pred = np.rint(pred_img.get_fdata()).astype(np.int16)

    # 确保形状一致
    if gt.shape != pred.shape:
        min_shape = tuple(min(a, b) for a, b in zip(gt.shape, pred.shape))
        gt = gt[:min_shape[0], :min_shape[1], :min_shape[2]]
        pred = pred[:min_shape[0], :min_shape[1], :min_shape[2]]

    spacing = tuple(float(s) for s in gt_img.header.get_zooms()[:3])
    case_id = Path(gt_file).name.replace(".nii.gz", "")

    results = {"case_id": case_id, "spacing": spacing, "metrics": {}}

    for c in range(num_classes):
        gt_c = (gt == c)
        pred_c = (pred == c)

        tp = np.sum(gt_c & pred_c)
        fp = np.sum(~gt_c & pred_c)
        fn = np.sum(gt_c & ~pred_c)
        tn = np.sum(~gt_c & ~pred_c)

        dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else np.nan
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan

        results["metrics"][c] = {
            "dice": float(dice) if not np.isnan(dice) else None,
            "iou": float(iou) if not np.isnan(iou) else None,
            "sensitivity": float(sensitivity) if not np.isnan(sensitivity) else None,
            "specificity": float(specificity) if not np.isnan(specificity) else None,
            "precision": float(precision) if not np.isnan(precision) else None,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "n_gt_voxels": int(np.sum(gt_c)),
            "n_pred_voxels": int(np.sum(pred_c)),
        }

    return results


def compute_metrics_on_folder(
    gt_folder: str, pred_folder: str, output_dir: str, num_classes: int = 11
) -> Dict:
    """对文件夹中的所有病例计算评估指标。"""
    print(f"\n{'='*70}")
    print(f"Step 2: 评估指标计算")
    print(f"{'='*70}")

    pred_files = sorted(subfiles(pred_folder, suffix=".nii.gz", join=False))
    gt_files = [join(gt_folder, pf) for pf in pred_files]
    pred_files = [join(pred_folder, pf) for pf in pred_files]

    all_results = []
    for gt_file, pred_file in tqdm(
        zip(gt_files, pred_files), total=len(gt_files), desc="计算指标"
    ):
        if not isfile(gt_file):
            print(f"警告: GT文件不存在 {gt_file}, 跳过")
            continue
        result = compute_metrics_per_case(gt_file, pred_file, num_classes)
        all_results.append(result)

    # 汇总统计
    summary = aggregate_results(all_results, num_classes)
    summary["n_cases"] = len(all_results)
    summary["per_case"] = all_results

    # 保存
    save_json(summary, join(output_dir, "evaluation_summary.json"))
    print(f"评估完成: {len(all_results)} 个病例")
    print(f"结果保存至: {join(output_dir, 'evaluation_summary.json')}")

    return summary


def aggregate_results(all_results: List[Dict], num_classes: int) -> Dict:
    """汇总所有病例的评估结果。"""
    summary = {"mean": {}, "std": {}, "per_class": {k: {} for k in range(num_classes)}}

    for c in range(num_classes):
        dice_vals = []
        iou_vals = []
        sens_vals = []
        spec_vals = []
        prec_vals = []

        for r in all_results:
            m = r["metrics"][c]
            if m["dice"] is not None:
                dice_vals.append(m["dice"])
            if m["iou"] is not None:
                iou_vals.append(m["iou"])
            if m["sensitivity"] is not None:
                sens_vals.append(m["sensitivity"])
            if m["specificity"] is not None:
                spec_vals.append(m["specificity"])
            if m["precision"] is not None:
                prec_vals.append(m["precision"])

        summary["per_class"][c] = {
            "dice_mean": float(np.mean(dice_vals)) if dice_vals else None,
            "dice_std": float(np.std(dice_vals)) if dice_vals else None,
            "iou_mean": float(np.mean(iou_vals)) if iou_vals else None,
            "iou_std": float(np.std(iou_vals)) if iou_vals else None,
            "sensitivity_mean": float(np.mean(sens_vals)) if sens_vals else None,
            "specificity_mean": float(np.mean(spec_vals)) if spec_vals else None,
            "precision_mean": float(np.mean(prec_vals)) if prec_vals else None,
            "n_valid": len(dice_vals),
            "n_total": len(all_results),
        }

    # 前景平均 (排除背景)
    fg_dice = []
    for c in range(1, num_classes):
        if summary["per_class"][c]["dice_mean"] is not None:
            fg_dice.append(summary["per_class"][c]["dice_mean"])
    summary["foreground_mean_dice"] = float(np.mean(fg_dice)) if fg_dice else None

    return summary


# =============================================================================
# 3. 混淆矩阵
# =============================================================================
def compute_confusion_matrix(
    pred_dir: str, gt_dir: str, output_dir: str, num_classes: int = 11
):
    """计算并可视化混淆矩阵。"""
    print(f"\n{'='*70}")
    print(f"Step 3: 混淆矩阵")
    print(f"{'='*70}")

    pred_files = sorted(subfiles(pred_dir, suffix=".nii.gz", join=False))

    all_gt_flat = []
    all_pred_flat = []

    for pf in tqdm(pred_files, desc="收集混淆矩阵数据"):
        gt_file = join(gt_dir, pf)
        pred_file = join(pred_dir, pf)
        if not isfile(gt_file):
            continue

        gt = np.rint(nib.load(gt_file).get_fdata()).astype(np.int16).flatten()
        pred = np.rint(nib.load(pred_file).get_fdata()).astype(np.int16).flatten()

        # 形状对齐
        min_len = min(len(gt), len(pred))
        all_gt_flat.append(gt[:min_len])
        all_pred_flat.append(pred[:min_len])

    all_gt = np.concatenate(all_gt_flat)
    all_pred = np.concatenate(all_pred_flat)

    cm = confusion_matrix(all_gt, all_pred, labels=range(num_classes))

    # 归一化混淆矩阵 (按行)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)

    # 保存数值
    np.save(join(output_dir, "confusion_matrix.npy"), cm)
    np.save(join(output_dir, "confusion_matrix_normalized.npy"), cm_normalized)

    # 分类报告
    report = classification_report(
        all_gt, all_pred, labels=range(num_classes),
        target_names=CLASS_NAMES, zero_division=0, output_dict=True
    )
    save_json(report, join(output_dir, "classification_report.json"))

    # 可视化
    _plot_confusion_matrix(cm_normalized, CLASS_NAMES, output_dir)
    print(f"混淆矩阵保存至: {output_dir}")

    return cm, cm_normalized


def _plot_confusion_matrix(cm_norm, class_names, output_dir):
    """绘制混淆矩阵热力图。"""
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))

    # 完整混淆矩阵
    sns.heatmap(
        cm_norm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=axes[0], vmin=0, vmax=1, cbar_kws={'label': 'Normalized'}
    )
    axes[0].set_title('Confusion Matrix (Normalized by Row)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Predicted', fontsize=12)
    axes[0].set_ylabel('Ground Truth', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].tick_params(axis='y', rotation=0)

    # 仅前景类 (排除背景)
    fg_cm = cm_norm[1:, 1:]
    fg_names = class_names[1:]
    sns.heatmap(
        fg_cm, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=fg_names, yticklabels=fg_names,
        ax=axes[1], vmin=0, vmax=1, cbar_kws={'label': 'Normalized'}
    )
    axes[1].set_title('Confusion Matrix (Foreground Classes Only)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('Ground Truth', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)

    plt.tight_layout()
    plt.savefig(join(output_dir, "confusion_matrix.png"), dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# 4. 模型可解释性 (Grad-CAM)
# =============================================================================
class GradCAM3D:
    """3D U-Net的Grad-CAM实现。

    通过对目标类别的梯度反向传播，计算编码器最后一层特征图的重要性权重，
    生成类激活热力图。
    """

    def __init__(self, model: torch.nn.Module, target_layer: str = None):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None

        # 自动查找最后一个卷积层
        if target_layer is None:
            target_layer = self._find_last_conv_layer()
        self._register_hooks(target_layer)

    def _find_last_conv_layer(self) -> str:
        """查找编码器最后一个卷积层。"""
        for name, module in reversed(list(self.model.named_modules())):
            if isinstance(module, (torch.nn.Conv3d, torch.nn.Conv2d)):
                return name
        raise ValueError("No Conv layer found in the model")

    def _register_hooks(self, target_layer: str):
        """注册前向和后向钩子。"""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        for name, module in self.model.named_modules():
            if name == target_layer:
                module.register_forward_hook(forward_hook)
                module.register_full_backward_hook(backward_hook)
                print(f"Grad-CAM hooked to layer: {name}")
                break

    def __call__(
        self, input_tensor: torch.Tensor, target_class: int
    ) -> np.ndarray:
        """生成Grad-CAM热力图。

        Args:
            input_tensor: 输入张量 [1, C, D, H, W]
            target_class: 目标类别索引

        Returns:
            cam: 类激活热力图 [D, H, W]
        """
        self.model.zero_grad()
        output = self.model(input_tensor)

        # 处理深层监督输出 (取最高分辨率)
        if isinstance(output, list):
            output = output[0]

        # 对目标类别求和并反向传播
        target = output[:, target_class].sum()
        target.backward()

        # 计算权重
        gradients = self.gradients  # [1, C, D, H, W]
        activations = self.activations  # [1, C, D', H', W']

        weights = torch.mean(gradients, dim=(2, 3, 4), keepdim=True)  # [1, C, 1, 1, 1]

        # 加权求和
        cam = torch.sum(weights * activations, dim=1).squeeze(0)  # [D', H', W']
        cam = torch.relu(cam)  # 仅保留正激活

        # 归一化
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.cpu().numpy()


def run_gradcam_analysis(
    model_folder: str,
    raw_data_dir: str,
    output_dir: str,
    folds: tuple = (0,),
    checkpoint_name: str = "checkpoint_final.pth",
    device: str = "cuda",
    num_cases: int = 5,
):
    """对部分验证集样本运行Grad-CAM分析。"""
    print(f"\n{'='*70}")
    print(f"Step 4: 模型可解释性 (Grad-CAM)")
    print(f"{'='*70}")

    try:
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
        from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    except ImportError as e:
        print(f"导入失败: {e}, 跳过可解释性分析")
        return

    device = torch.device(device if torch.cuda.is_available() else "cpu")

    # 加载模型
    plans = load_json(join(model_folder, "plans.json"))
    dataset_json = load_json(join(model_folder, "dataset.json"))
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration("3d_fullres")

    checkpoint = torch.load(
        join(model_folder, f"fold_{folds[0]}", checkpoint_name),
        map_location="cpu", weights_only=False
    )

    network = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        determine_num_input_channels(plans_manager, configuration_manager, dataset_json),
        plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
        deep_supervision=False,
    )
    network.load_state_dict(checkpoint["network_weights"])
    network = network.to(device)
    network.eval()

    # 获取验证集样本
    splits = load_json(str(PREPROCESSED_DIR / "splits_final.json"))
    val_keys = splits[folds[0]]["val"][:num_cases]

    # 加载预处理器
    preprocessor = DefaultPreprocessor(verbose=False)

    gradcam = GradCAM3D(network)

    gradcam_dir = join(output_dir, "gradcam")
    maybe_mkdir_p(gradcam_dir)

    results = {}

    for case_key in tqdm(val_keys, desc="Grad-CAM分析"):
        try:
            # 加载原始数据
            data_file = str(RAW_DIR / "imagesTr" / f"{case_key}_0000.nii.gz")
            seg_file = str(RAW_DIR / "labelsTr" / f"{case_key}.nii.gz")

            data_npy = preprocessor.run_case(
                [data_file], [seg_file],
                plans_manager, configuration_manager, dataset_json
            )
            if data_npy is None:
                continue

            data = data_npy[0][0]  # [D, H, W]
            seg = data_npy[1][0]    # [D, H, W]

            # 找到包含结石的切片
            stone_slices = np.where(np.any(seg == 1, axis=(1, 2)))[0]
            if len(stone_slices) == 0:
                print(f"  {case_key}: 无结石，跳过")
                continue

            # 取中间几个切片
            mid_slice = stone_slices[len(stone_slices) // 2]

            # 构建patch
            patch_size = configuration_manager.patch_size
            d_start = max(0, mid_slice - patch_size[0] // 2)
            d_end = min(data.shape[0], d_start + patch_size[0])
            if d_end - d_start < patch_size[0]:
                d_start = max(0, data.shape[0] - patch_size[0])
                d_end = d_start + patch_size[0]

            h_start = data.shape[1] // 2 - patch_size[1] // 2
            w_start = data.shape[2] // 2 - patch_size[2] // 2

            patch = data[
                d_start:d_end,
                h_start:h_start + patch_size[1],
                w_start:w_start + patch_size[2]
            ]
            patch_seg = seg[
                d_start:d_end,
                h_start:h_start + patch_size[1],
                w_start:w_start + patch_size[2]
            ]

            # 添加batch和channel维度
            input_tensor = torch.from_numpy(patch).float().unsqueeze(0).unsqueeze(0).to(device)

            # 对结石类(class 1)和腺体类(class 2)生成CAM
            cam_stone = gradcam(input_tensor, target_class=1)
            cam_gland = gradcam(input_tensor, target_class=2)

            # 保存结果
            case_result = {
                "case_id": case_key,
                "stone_slices": stone_slices.tolist(),
                "mid_slice": int(mid_slice),
                "patch_range": f"d:{d_start}-{d_end}, h:{h_start}-{h_start+patch_size[1]}, w:{w_start}-{w_start+patch_size[2]}",
            }

            # 保存中间切片
            _save_gradcam_slices(
                gradcam_dir, case_key, patch, patch_seg, cam_stone, cam_gland,
                mid_slice - d_start
            )

            results[case_key] = case_result

        except Exception as e:
            print(f"  {case_key}: Grad-CAM失败 - {e}")
            import traceback
            traceback.print_exc()

    save_json(results, join(gradcam_dir, "gradcam_results.json"))
    print(f"Grad-CAM结果保存至: {gradcam_dir}")


def _save_gradcam_slices(
    output_dir: str, case_id: str,
    image: np.ndarray, seg: np.ndarray,
    cam_stone: np.ndarray, cam_gland: np.ndarray,
    mid_idx: int
):
    """保存Grad-CAM可视化切片。"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    slice_idx = mid_idx if mid_idx < image.shape[0] else image.shape[0] // 2

    # 原始CT
    axes[0, 0].imshow(image[slice_idx], cmap='gray')
    axes[0, 0].set_title('CT Image', fontsize=12)
    axes[0, 0].axis('off')

    # Ground Truth
    gt_vis = np.zeros(image[slice_idx].shape + (3,), dtype=np.uint8)
    for c in [1, 2, 3, 4, 5, 6]:
        mask = seg[slice_idx] == c
        if mask.any():
            color = CLASS_COLORS[c]
            gt_vis[mask] = color
    axes[0, 1].imshow(gt_vis)
    axes[0, 1].set_title('Ground Truth', fontsize=12)
    axes[0, 1].axis('off')

    # 图例
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, color=np.array(c) / 255, label=CLASS_NAMES_CN[i])
        for i, c in CLASS_COLORS.items() if i in [1, 2, 3, 4, 5, 6]
    ]
    axes[0, 2].legend(handles=legend_elements, loc='center', fontsize=10)
    axes[0, 2].axis('off')
    axes[0, 2].set_title('Legend', fontsize=12)

    # Grad-CAM: Stone
    cam_resized = _resize_cam(cam_stone, image[slice_idx].shape)
    axes[1, 0].imshow(image[slice_idx], cmap='gray')
    axes[1, 0].imshow(cam_resized, cmap='jet', alpha=0.5)
    axes[1, 0].set_title(f'Grad-CAM: Stone (class 1)', fontsize=12)
    axes[1, 0].axis('off')

    # Grad-CAM: Gland
    cam_resized = _resize_cam(cam_gland, image[slice_idx].shape)
    axes[1, 1].imshow(image[slice_idx], cmap='gray')
    axes[1, 1].imshow(cam_resized, cmap='jet', alpha=0.5)
    axes[1, 1].set_title(f'Grad-CAM: Gland (class 2)', fontsize=12)
    axes[1, 1].axis('off')

    # Overlay
    axes[1, 2].imshow(image[slice_idx], cmap='gray')
    axes[1, 2].imshow(cam_resized, cmap='jet', alpha=0.3)
    # 叠加GT轮廓
    for c in [1, 2]:
        cnt = seg[slice_idx] == c
        if cnt.any():
            from scipy import ndimage
            edges = cnt.astype(float) - ndimage.binary_erosion(cnt).astype(float)
            axes[1, 2].contour(edges, colors=[np.array(CLASS_COLORS[c]) / 255], linewidths=1)
    axes[1, 2].set_title('Grad-CAM + GT Contours', fontsize=12)
    axes[1, 2].axis('off')

    plt.suptitle(f'Grad-CAM Analysis: {case_id}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(join(output_dir, f"{case_id}_gradcam.png"), dpi=150, bbox_inches='tight')
    plt.close()


def _resize_cam(cam: np.ndarray, target_shape: tuple) -> np.ndarray:
    """将CAM调整到目标尺寸。"""
    from scipy.ndimage import zoom
    if cam.shape[0] == 1:
        cam = cam[0]
    zoom_factors = (target_shape[0] / cam.shape[0], target_shape[1] / cam.shape[1])
    return zoom(cam, zoom_factors, order=1)


# =============================================================================
# 5. 训练曲线可视化
# =============================================================================
def plot_training_curves(metrics_file: str, output_dir: str):
    """绘制训练曲线。"""
    print(f"\n{'='*70}")
    print(f"Step 5: 训练曲线可视化")
    print(f"{'='*70}")

    with open(metrics_file) as f:
        metrics = json.load(f)

    epochs = metrics["sampled_epochs"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 损失曲线
    axes[0, 0].plot(epochs, metrics["sampled_train_losses"], 'b-', label='Train Loss', alpha=0.7)
    axes[0, 0].plot(epochs, metrics["sampled_val_losses"], 'r-', label='Val Loss', alpha=0.7)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)

    # Dice曲线
    axes[0, 1].plot(epochs, metrics["sampled_mean_fg_dice"], 'b-', label='Mean FG Dice', alpha=0.7)
    axes[0, 1].plot(epochs, metrics["sampled_ema_fg_dice"], 'r-', label='EMA FG Dice', alpha=0.7)
    axes[0, 1].axhline(
        y=metrics["best_ema"], color='g', linestyle='--',
        label=f'Best EMA: {metrics["best_ema"]:.3f}'
    )
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Dice Score', fontsize=12)
    axes[0, 1].set_title('Foreground Dice Score', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    # 逐类Dice (有效类)
    active_classes = metrics.get("active_class_names", [])
    colors = plt.cm.tab10(np.linspace(0, 1, len(active_classes)))
    for i, name in enumerate(active_classes):
        key = f"sampled_dice_{name}"
        if key in metrics:
            axes[1, 0].plot(epochs, metrics[key], color=colors[i], label=name, alpha=0.7)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Dice Score', fontsize=12)
    axes[1, 0].set_title('Per-Class Dice Score', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=9, loc='lower right')
    axes[1, 0].grid(True, alpha=0.3)

    # 学习率曲线
    lrs = [float(metrics["sampled_train_losses"][i]) * 0 for i in range(len(epochs))]
    # 从checkpoint提取的lrs
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
    axes[1, 1].set_title('Learning Rate Schedule (PolyLR)', fontsize=14, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    # 使用PolyLR公式绘制
    poly_lrs = [0.01 * (1 - e / 1000) ** 0.9 for e in epochs]
    axes[1, 1].plot(epochs, poly_lrs, 'g-', alpha=0.7)
    axes[1, 1].set_yscale('log')

    plt.suptitle(
        f'nnU-Net Training Curves - Dataset001_XXY (fold 0)\n'
        f'Best EMA Dice: {metrics["best_ema"]:.4f} | '
        f'Final Mean Dice: {metrics["final_effective_mean_fg_dice"]:.4f}',
        fontsize=14, fontweight='bold'
    )
    plt.tight_layout()
    plt.savefig(join(output_dir, "training_curves.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"训练曲线保存至: {join(output_dir, 'training_curves.png')}")


# =============================================================================
# 6. 逐类Dice分布图
# =============================================================================
def plot_per_class_dice_distribution(summary: Dict, output_dir: str):
    """绘制逐类Dice分布箱线图。"""
    print(f"\n{'='*70}")
    print(f"Step 6: Dice分布可视化")
    print(f"{'='*70}")

    per_case = summary.get("per_case", [])
    if not per_case:
        return

    # 收集每类Dice
    class_dice = defaultdict(list)
    for case in per_case:
        for c in range(1, 11):  # 排除背景
            m = case["metrics"][c]
            if m["dice"] is not None and m["dice"] > 0.001:
                class_dice[c].append(m["dice"])

    # 仅保留有效类
    valid_classes = {c: vals for c, vals in class_dice.items() if len(vals) > 0}
    if not valid_classes:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    data = list(valid_classes.values())
    labels = [CLASS_NAMES[c] for c in valid_classes.keys()]
    colors = [np.array(CLASS_COLORS[c]) / 255 for c in valid_classes.keys()]

    bp = ax.boxplot(data, labels=labels, patch_artist=True, showmeans=True,
                    meanprops=dict(marker='D', markerfacecolor='red', markersize=6))

    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Dice Score', fontsize=12)
    ax.set_title('Per-Class Dice Score Distribution Across Validation Cases', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis='y', alpha=0.3)

    # 添加均值标注
    for i, (c, vals) in enumerate(valid_classes.items()):
        mean_val = np.mean(vals)
        ax.annotate(
            f'{mean_val:.3f}', (i + 1, mean_val),
            textcoords="offset points", xytext=(0, 10),
            ha='center', fontsize=8, color='red'
        )

    plt.tight_layout()
    plt.savefig(join(output_dir, "per_class_dice_distribution.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Dice分布图保存至: {join(output_dir, 'per_class_dice_distribution.png')}")


# =============================================================================
# 7. 综合Dashboard
# =============================================================================
def plot_summary_dashboard(
    summary: Dict, training_metrics: Dict, output_dir: str
):
    """生成综合评估仪表板。"""
    print(f"\n{'='*70}")
    print(f"Step 7: 综合评估仪表板")
    print(f"{'='*70}")

    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

    # (0,0): 训练损失曲线
    ax1 = fig.add_subplot(gs[0, 0])
    epochs = training_metrics["sampled_epochs"]
    ax1.plot(epochs, training_metrics["sampled_train_losses"], 'b-', alpha=0.7, linewidth=1)
    ax1.plot(epochs, training_metrics["sampled_val_losses"], 'r-', alpha=0.7, linewidth=1)
    ax1.set_title('Loss Curves', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend(['Train', 'Val'], fontsize=8)
    ax1.grid(True, alpha=0.3)

    # (0,1): 训练Dice曲线
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, training_metrics["sampled_mean_fg_dice"], 'b-', alpha=0.7, linewidth=1)
    ax2.plot(epochs, training_metrics["sampled_ema_fg_dice"], 'r-', alpha=0.7, linewidth=1)
    ax2.axhline(y=training_metrics["best_ema"], color='g', linestyle='--')
    ax2.set_title('Dice Score Progress', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Dice')
    ax2.legend(['Mean FG', 'EMA', f'Best: {training_metrics["best_ema"]:.3f}'], fontsize=8)
    ax2.grid(True, alpha=0.3)

    # (0,2): 逐类Dice柱状图
    ax3 = fig.add_subplot(gs[0, 2])
    active_classes = training_metrics.get("active_class_names", CLASS_NAMES[1:7])
    final_dice = [float(training_metrics["sampled_dice_" + name][-1]) for name in active_classes]
    colors = [np.array(CLASS_COLORS[i + 1]) / 255 for i in range(len(active_classes))]
    bars = ax3.bar(range(len(active_classes)), final_dice, color=colors, alpha=0.8)
    ax3.set_xticks(range(len(active_classes)))
    ax3.set_xticklabels(active_classes, rotation=45, ha='right')
    ax3.set_ylim(0, 1.1)
    ax3.set_title('Per-Class Dice (Final Epoch)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Dice Score')
    for bar, val in zip(bars, final_dice):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{val:.3f}', ha='center', fontsize=8)
    ax3.grid(True, alpha=0.3, axis='y')

    # (1,0): Dice分布箱线图
    ax4 = fig.add_subplot(gs[1, :2])
    per_case = summary.get("per_case", [])
    class_dice = defaultdict(list)
    for case in per_case:
        for c in range(1, 11):
            m = case["metrics"][c]
            if m["dice"] is not None and m["dice"] > 0.001:
                class_dice[c].append(m["dice"])

    valid_classes = {c: vals for c, vals in class_dice.items() if len(vals) > 0}
    if valid_classes:
        data = list(valid_classes.values())
        labels = [CLASS_NAMES[c] for c in valid_classes.keys()]
        colors = [np.array(CLASS_COLORS[c]) / 255 for c in valid_classes.keys()]
        bp = ax4.boxplot(data, labels=labels, patch_artist=True, showmeans=True,
                         meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax4.set_title('Per-Class Dice Distribution (Validation Set)', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Dice Score')
        ax4.set_ylim(0, 1.05)
        ax4.grid(True, alpha=0.3, axis='y')

    # (1,2): 评估指标汇总表
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    if summary.get("per_class"):
        table_data = []
        for c in range(1, 11):
            pc = summary["per_class"].get(str(c), {}) or summary["per_class"].get(c, {})
            if pc.get("dice_mean") is not None and pc["dice_mean"] > 0.01:
                table_data.append([
                    CLASS_NAMES[c],
                    f'{pc["dice_mean"]:.3f}±{pc["dice_std"]:.3f}' if pc.get("dice_std") else f'{pc["dice_mean"]:.3f}',
                    f'{pc["iou_mean"]:.3f}' if pc.get("iou_mean") else 'N/A',
                ])

        if table_data:
            table = ax5.table(
                cellText=table_data,
                colLabels=['Class', 'Dice', 'IoU'],
                cellLoc='center', loc='center',
                colWidths=[0.4, 0.35, 0.25],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.3)
            ax5.set_title('Evaluation Metrics', fontsize=12, fontweight='bold')

    # (2,0): 混淆矩阵 (小图)
    ax6 = fig.add_subplot(gs[2, :2])
    cm_file = join(output_dir, "confusion_matrix_normalized.npy")
    if isfile(cm_file):
        cm_norm = np.load(cm_file)
        # 仅前景类
        fg_cm = cm_norm[1:7, 1:7]
        fg_names = CLASS_NAMES[1:7]
        sns.heatmap(
            fg_cm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=fg_names, yticklabels=fg_names,
            ax=ax6, vmin=0, vmax=1, cbar_kws={'label': 'Normalized'}
        )
        ax6.set_title('Confusion Matrix (Foreground)', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Predicted')
        ax6.set_ylabel('Ground Truth')

    # (2,2): 训练信息汇总
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.axis('off')
    info_text = (
        f"Training Summary\n"
        f"{'─'*30}\n"
        f"Dataset: {DATASET_NAME}\n"
        f"Trainer: {TRAINER_NAME}\n"
        f"Fold: 0 / 5-fold CV\n"
        f"Train samples: 51\n"
        f"Val samples: 13\n"
        f"{'─'*30}\n"
        f"Total epochs: 1000\n"
        f"Training time: {training_metrics['total_training_time_s']/3600:.1f}h\n"
        f"{'─'*30}\n"
        f"Best EMA Dice: {training_metrics['best_ema']:.4f}\n"
        f"Final Mean Dice: {training_metrics['final_effective_mean_fg_dice']:.4f}\n"
        f"{'─'*30}\n"
        f"Stone Dice: {training_metrics['sampled_dice_stone'][-1]:.4f}\n"
        f"Gland Dice: {training_metrics['sampled_dice_gland'][-1]:.4f}\n"
    )
    ax7.text(0.05, 0.95, info_text, transform=ax7.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle(
        '颌下腺结石分割模型 - 综合评估报告\n'
        'Submandibular Gland Stone Segmentation - Comprehensive Evaluation',
        fontsize=16, fontweight='bold', y=0.98
    )
    plt.savefig(join(output_dir, "evaluation_dashboard.png"), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"综合仪表板保存至: {join(output_dir, 'evaluation_dashboard.png')}")


# =============================================================================
# 主流程
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="颌下腺结石分割模型综合评估工具"
    )
    parser.add_argument(
        "--model-folder", type=str,
        default=str(RESULTS_DIR),
        help="训练好的模型文件夹"
    )
    parser.add_argument(
        "--raw-data-dir", type=str,
        default=str(RAW_DIR),
        help="原始数据目录"
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(EVAL_OUTPUT_DIR),
        help="评估结果输出目录"
    )
    parser.add_argument(
        "--folds", type=int, nargs="+", default=[0],
        help="使用的fold"
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="计算设备 (cuda/cpu)"
    )
    parser.add_argument(
        "--skip-inference", action="store_true",
        help="跳过推理步骤，使用已有预测"
    )
    parser.add_argument(
        "--skip-interpretability", action="store_true",
        help="跳过可解释性分析"
    )
    parser.add_argument(
        "--num-gradcam-cases", type=int, default=5,
        help="Grad-CAM分析的病例数"
    )
    parser.add_argument(
        "--case-id", type=str, default=None,
        help="仅评估指定病例"
    )

    args = parser.parse_args()

    # 创建输出目录
    model_folder = args.model_folder
    output_dir = args.output_dir
    raw_data_dir = args.raw_data_dir

    pred_dir = join(output_dir, "predictions")
    gt_dir = join(raw_data_dir, "labelsTr")

    maybe_mkdir_p(output_dir)
    maybe_mkdir_p(pred_dir)

    # 检查GPU
    if args.device == "cuda" and not torch.cuda.is_available():
        print("警告: CUDA不可用，切换到CPU")
        args.device = "cpu"

    print(f"\n{'#'*70}")
    print(f"# 颌下腺结石分割模型 - 综合评估")
    print(f"# Model: {model_folder}")
    print(f"# Output: {output_dir}")
    print(f"# Device: {args.device}")
    print(f"{'#'*70}")

    # Step 1: 推理
    if not args.skip_inference:
        pred_dir = run_inference(
            model_folder=model_folder,
            raw_data_dir=raw_data_dir,
            output_dir=pred_dir,
            folds=tuple(args.folds),
            device=args.device,
        )

    # Step 2: 评估指标
    if args.case_id:
        # 单病例评估
        gt_file = join(gt_dir, f"{args.case_id}.nii.gz")
        pred_file = join(pred_dir, f"{args.case_id}.nii.gz")
        result = compute_metrics_per_case(gt_file, pred_file)
        save_json(result, join(output_dir, f"eval_{args.case_id}.json"))
        print(f"\n病例 {args.case_id} 评估结果:")
        for c in range(1, 11):
            m = result["metrics"][c]
            if m["dice"] is not None and m["dice"] > 0.001:
                print(f"  {CLASS_NAMES[c]}: Dice={m['dice']:.4f}, IoU={m['iou']:.4f}")
    else:
        # 全验证集评估
        summary = compute_metrics_on_folder(gt_dir, pred_dir, output_dir)

        # Step 3: 混淆矩阵
        cm, cm_norm = compute_confusion_matrix(pred_dir, gt_dir, output_dir)

        # Step 4: 可解释性
        if not args.skip_interpretability:
            run_gradcam_analysis(
                model_folder=model_folder,
                raw_data_dir=raw_data_dir,
                output_dir=output_dir,
                folds=tuple(args.folds),
                device=args.device,
                num_cases=args.num_gradcam_cases,
            )

        # Step 5: 训练曲线
        metrics_file = join(
            model_folder, f"fold_{args.folds[0]}", "training_metrics.json"
        )
        if isfile(metrics_file):
            with open(metrics_file) as f:
                training_metrics = json.load(f)
            plot_training_curves(metrics_file, output_dir)

            # Step 6: Dice分布
            plot_per_class_dice_distribution(summary, output_dir)

            # Step 7: 综合仪表板
            plot_summary_dashboard(summary, training_metrics, output_dir)

    print(f"\n{'='*70}")
    print(f"评估完成! 所有结果保存至: {output_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()