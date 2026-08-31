# -*- coding: utf-8 -*-
"""口内扪及相关深度/高度，以及到皮肤距离。

临床假设：能用手摸到 → 难度 1，摸不到 → 难度 2。
近似量：
  dist_to_oral_air_mm   质心到口腔内气体（口底黏膜侧）的最短距离
  dist_to_skin_mm       质心到体外皮肤（与图像边界连通的空气）的最短距离
  dist_to_any_air_mm    质心到任意空气的最短距离（口腔闭合时的后备）
  height_along_s_mm     相对左右下颌角中点、沿局部头侧轴的高度
  anterior_along_ap_mm  沿局部前向（指向颏点）的位置，越大越靠前
  lateral_from_midline_mm  相对中线的左右偏距
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "test"))
from extract_submandibular_roi import build_local_axes  # noqa: E402

AIR_HU = -400
MIN_ORAL_VOXELS = 80
ORAL_BOX_MARGIN_MM = 40.0
ORAL_SUPERIOR_EXTRA_MM = 45.0

DATASET = Path(__file__).resolve().parents[1] / "nnUNet_raw" / "Dataset001_XXY"
CT_DIRS = (DATASET / "imagesTr", DATASET / "imagesTest")

PALPATION_FIELDS = [
    "dist_to_skin_mm",
    "dist_to_oral_air_mm",
    "dist_to_any_air_mm",
    "height_along_s_mm",
    "anterior_along_ap_mm",
    "lateral_from_midline_mm",
]


def find_ct_path(case_id: str) -> Path | None:
    name = f"image_{case_id}_0000.nii.gz"
    for folder in CT_DIRS:
        path = folder / name
        if path.is_file():
            return path
    return None


def voxels_to_world(affine: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    ijk = np.atleast_2d(np.asarray(ijk, dtype=np.float64))
    homog = np.c_[ijk, np.ones(len(ijk))]
    return (homog @ affine.T)[:, :3]


def ijk_dir_to_world(affine: np.ndarray, vec: np.ndarray) -> np.ndarray:
    w = affine[:3, :3] @ np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(w))
    if n < 1e-12:
        raise ValueError("zero-length direction")
    return w / n


def local_frame_world(affine, left_ijk, right_ijk, chin_ijk, reference_ijk):
    origin_ijk, e_lr, e_ap, e_s = build_local_axes(left_ijk, right_ijk, chin_ijk, reference_ijk)
    return (
        voxels_to_world(affine, origin_ijk)[0],
        ijk_dir_to_world(affine, e_lr),
        ijk_dir_to_world(affine, e_ap),
        ijk_dir_to_world(affine, e_s),
    )


def local_position_features(affine, centroid_ijk, left_ijk, right_ijk, chin_ijk) -> dict:
    origin_w, e_lr_w, e_ap_w, e_s_w = local_frame_world(
        affine, left_ijk, right_ijk, chin_ijk, centroid_ijk
    )
    c_w = voxels_to_world(affine, centroid_ijk)[0]
    d = c_w - origin_w
    return {
        "height_along_s_mm": float(np.dot(d, e_s_w)),
        "anterior_along_ap_mm": float(np.dot(d, e_ap_w)),
        "lateral_from_midline_mm": float(abs(np.dot(d, e_lr_w))),
    }


def _border_touching_labels(labeled: np.ndarray) -> set[int]:
    labels = set()
    for sl in (
        labeled[0], labeled[-1],
        labeled[:, 0], labeled[:, -1],
        labeled[:, :, 0], labeled[:, :, -1],
    ):
        labels.update(int(v) for v in np.unique(sl) if v != 0)
    return labels


def build_air_maps(ct: np.ndarray, affine: np.ndarray, left_ijk, right_ijk, chin_ijk, reference_ijk):
    spacing = tuple(float(np.linalg.norm(affine[:3, i])) for i in range(3))
    air = ct < AIR_HU
    labeled, nlab = ndimage.label(air)
    ext_ids = _border_touching_labels(labeled) if nlab else set()
    external_air = np.isin(labeled, list(ext_ids)) if ext_ids else np.zeros_like(air)
    internal_air = air & ~external_air
    oral_air = _select_oral_air(internal_air, affine, left_ijk, right_ijk, chin_ijk, reference_ijk)
    dist_skin = ndimage.distance_transform_edt(~external_air, sampling=spacing)
    dist_any = ndimage.distance_transform_edt(~air, sampling=spacing)
    if int(oral_air.sum()) >= MIN_ORAL_VOXELS:
        dist_oral = ndimage.distance_transform_edt(~oral_air, sampling=spacing)
    else:
        dist_oral = None
    return {
        "dist_skin": dist_skin,
        "dist_oral": dist_oral,
        "dist_any": dist_any,
        "n_oral": int(oral_air.sum()),
        "n_internal": int(internal_air.sum()),
    }


def _select_oral_air(internal_air, affine, left_ijk, right_ijk, chin_ijk, reference_ijk):
    if not internal_air.any():
        return internal_air
    origin_w, e_lr_w, e_ap_w, e_s_w = local_frame_world(
        affine, left_ijk, right_ijk, chin_ijk, reference_ijk
    )
    left_w = voxels_to_world(affine, left_ijk)[0]
    right_w = voxels_to_world(affine, right_ijk)[0]
    chin_w = voxels_to_world(affine, chin_ijk)[0]
    anchors = np.vstack([left_w, right_w, chin_w])
    lr_half = 0.5 * float(np.linalg.norm(right_w - left_w)) + ORAL_BOX_MARGIN_MM
    ap_lo = float(min(np.dot(anchors - origin_w, e_ap_w))) - 15.0
    ap_hi = float(max(np.dot(anchors - origin_w, e_ap_w))) + ORAL_BOX_MARGIN_MM
    s_lo = float(min(np.dot(anchors - origin_w, e_s_w))) - 15.0
    s_hi = float(max(np.dot(anchors - origin_w, e_s_w))) + ORAL_SUPERIOR_EXTRA_MM

    coords = np.argwhere(internal_air)
    world = voxels_to_world(affine, coords)
    d = world - origin_w
    lr = np.abs(d @ e_lr_w)
    ap = d @ e_ap_w
    s = d @ e_s_w
    keep = (lr <= lr_half) & (ap >= ap_lo) & (ap <= ap_hi) & (s >= s_lo) & (s <= s_hi)
    oral = np.zeros_like(internal_air)
    if keep.any():
        sel = coords[keep]
        oral[sel[:, 0], sel[:, 1], sel[:, 2]] = True
    return oral


def _sample(dist, ijk) -> float:
    i, j, k = np.clip(np.round(ijk).astype(int), 0, np.array(dist.shape) - 1)
    return float(dist[i, j, k])


def empty_palpation() -> dict:
    return {k: float("nan") for k in PALPATION_FIELDS}


def palpation_at_centroid(maps: dict, centroid_ijk, affine, left_ijk, right_ijk, chin_ijk) -> dict:
    out = local_position_features(affine, centroid_ijk, left_ijk, right_ijk, chin_ijk)
    out["dist_to_skin_mm"] = _sample(maps["dist_skin"], centroid_ijk)
    out["dist_to_any_air_mm"] = _sample(maps["dist_any"], centroid_ijk)
    if maps["dist_oral"] is None:
        out["dist_to_oral_air_mm"] = float("nan")
    else:
        out["dist_to_oral_air_mm"] = _sample(maps["dist_oral"], centroid_ijk)
    return {k: float(out[k]) for k in PALPATION_FIELDS}
