"""清理腺体（label=2）小连通域：体素数 <= 10000 的改为背景。"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

GLAND_LABEL = 2
MIN_VOXELS = 10000


def clean_gland_labels(data: np.ndarray, min_voxels: int = MIN_VOXELS) -> tuple[np.ndarray, dict]:
    arr = np.array(data, copy=True)
    labeled, n = ndimage.label(arr == GLAND_LABEL)
    removed = 0
    kept = 0
    for i in range(1, n + 1):
        if int((labeled == i).sum()) <= min_voxels:
            arr[labeled == i] = 0
            removed += 1
        else:
            kept += 1
    stats = {"component_count": int(n), "removed_count": removed, "kept_count": kept}
    return arr, stats


def process_file(
    src: Path,
    dst: Path,
    min_voxels: int = MIN_VOXELS,
    dry_run: bool = False,
) -> dict:
    img = nib.load(str(src))
    data = np.rint(img.get_fdata()).astype(np.int16)
    cleaned, stats = clean_gland_labels(data, min_voxels=min_voxels)
    stats["file"] = src.name
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(cleaned.astype(data.dtype), img.affine, img.header), str(dst))
    return stats
