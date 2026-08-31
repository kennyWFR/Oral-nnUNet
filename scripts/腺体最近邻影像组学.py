"""
单结石病例：提取「距离结石最近的腺体连通域」的 PyRadiomics 特征。

距离定义：结石外表面体素到腺体 mask 的 EDT 最小值（体素），与 结石取出距离.py 一致。
仅处理 labelsTr_cleaned 中结石连通域数 = 1 的病例。

默认：Original + Wavelet + LoG，全部特征类，binWidth=25（与结石影像组学.py 一致）。

推荐环境：
  C:\\Users\\Junbo\\miniconda3\\envs\\pyrad39\\python.exe scripts/腺体最近邻影像组学.py

试跑：
  python scripts/腺体最近邻影像组学.py --limit 2
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY" / "imagesTr"
DEFAULT_LABELS_DIR = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY" / "labelsTr_cleaned"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY" / "nearest_gland_radiomics_features.csv"

STONE_LABEL = 1
GLAND_LABEL = 2

META_COLUMNS = [
    "image_id",
    "case_id",
    "stone_id",
    "stone_count_in_image",
    "nearest_gland_id",
    "min_surface_dist_to_gland_voxels",
    "gland_volume_voxels",
    "gland_centroid_i",
    "gland_centroid_j",
    "gland_centroid_k",
    "radiomics_status",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_module(name: str, rel_path: str):
    path = PROJECT_ROOT / "scripts" / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    for p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "test"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec.loader.exec_module(mod)
    return mod


_rad_mod = _load_module("stone_radiomics", "结石影像组学.py")
_ext_mod = _load_module("stone_extraction", "结石取出距离.py")


def norm_case_id(case_id: str) -> str:
    s = str(case_id).strip()
    if s.startswith("image_"):
        return s[6:]
    return s


def find_nearest_gland(
    stone_mask_ijk: np.ndarray,
    gland_labeled: np.ndarray,
    num_glands: int,
) -> tuple[int | None, float]:
    """返回 (最近腺体连通域编号, 最小外表面 EDT 距离体素)。"""
    best_gid: int | None = None
    best_min = float("inf")
    for gid in range(1, num_glands + 1):
        gland_mask = gland_labeled == gid
        min_d, _ = _ext_mod.stone_surface_distances_to_gland(stone_mask_ijk, gland_mask)
        if min_d < best_min:
            best_min = min_d
            best_gid = gid
    if best_gid is None:
        return None, float("nan")
    return best_gid, best_min


def extract_case_features(
    case_id: str,
    image_path: Path,
    label_path: Path,
    extractor,
) -> tuple[list[dict], list[str]]:
    image_sitk = sitk.ReadImage(str(image_path))
    label_sitk = sitk.ReadImage(str(label_path))

    if image_sitk.GetSize() != label_sitk.GetSize():
        raise ValueError(f"{case_id}: CT 与 mask 尺寸不一致")

    label_zyx = sitk.GetArrayFromImage(label_sitk)
    label_ijk = np.transpose(label_zyx, (2, 1, 0))

    stone_mask_ijk = label_ijk == STONE_LABEL
    if not stone_mask_ijk.any():
        logger.info("%s: 无结石，跳过", case_id)
        return [], []

    stone_labeled, stone_count = ndimage.label(stone_mask_ijk)
    if stone_count != 1:
        logger.info("%s: 结石数 %d，非单结石，跳过", case_id, stone_count)
        return [], []

    gland_labeled, num_glands = ndimage.label(label_ijk == GLAND_LABEL)
    if num_glands == 0:
        logger.warning("%s: 无腺体连通域，跳过", case_id)
        return [], []

    stone_mask = stone_labeled == 1
    nearest_gid, min_dist_vox = find_nearest_gland(stone_mask, gland_labeled, num_glands)
    if nearest_gid is None:
        logger.warning("%s: 未找到最近腺体", case_id)
        return [], []

    gland_mask_ijk = gland_labeled == nearest_gid
    gi, gj, gk = _rad_mod.centroid_voxel_indices(gland_mask_ijk)
    gland_volume = int(gland_mask_ijk.sum())

    gland_mask_zyx = np.transpose(gland_mask_ijk, (2, 1, 0))
    mask_sitk = _rad_mod.sitk_mask_from_component(label_sitk, gland_mask_zyx)

    row = {
        "image_id": case_id,
        "case_id": norm_case_id(case_id),
        "stone_id": 1,
        "stone_count_in_image": 1,
        "nearest_gland_id": nearest_gid,
        "min_surface_dist_to_gland_voxels": round(min_dist_vox, 3),
        "gland_volume_voxels": gland_volume,
        "gland_centroid_i": round(gi, 3),
        "gland_centroid_j": round(gj, 3),
        "gland_centroid_k": round(gk, 3),
        "radiomics_status": "ok",
    }

    feature_names: list[str] = []
    try:
        result = extractor.execute(image_sitk, mask_sitk, label=1)
        for key, value in result.items():
            if key.startswith("diagnostics_"):
                continue
            if key not in feature_names:
                feature_names.append(key)
            row[key] = float(value) if value is not None else ""
    except Exception as exc:
        logger.warning("%s 最近腺体 %s 提取失败: %s", case_id, nearest_gid, exc)
        row["radiomics_status"] = f"error: {exc}"

    return [row], feature_names


def process_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_csv: Path,
    limit: int | None = None,
) -> None:
    images_dir = images_dir.resolve()
    labels_dir = labels_dir.resolve()
    output_csv = output_csv.resolve()

    image_index = _rad_mod.build_image_index(images_dir)
    label_index = _rad_mod.build_label_index(labels_dir)
    case_ids = sorted(set(image_index) & set(label_index))

    if limit is not None:
        case_ids = case_ids[:limit]
        logger.info("试跑模式：仅处理前 %d 例", limit)

    extractor = _rad_mod.build_extractor()
    all_rows: list[dict] = []
    all_feature_names: list[str] = []

    for idx, case_id in enumerate(case_ids, start=1):
        logger.info("[%d/%d] %s", idx, len(case_ids), case_id)
        rows, feature_names = extract_case_features(
            case_id,
            image_index[case_id],
            label_index[case_id],
            extractor,
        )
        for name in feature_names:
            if name not in all_feature_names:
                all_feature_names.append(name)
        all_rows.extend(rows)

    columns = META_COLUMNS + sorted(all_feature_names)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    ok_rows = sum(1 for r in all_rows if r.get("radiomics_status") == "ok")
    logger.info("=" * 60)
    logger.info("扫描病例数: %d", len(case_ids))
    logger.info("单结石输出行数: %d (成功 %d)", len(all_rows), ok_rows)
    logger.info("特征列数: %d", len(all_feature_names))
    logger.info("CSV: %s", output_csv)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="单结石最近腺体连通域 PyRadiomics 特征")
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--limit", type=int, default=None, help="试跑：仅扫描前 N 例")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_dataset(args.images_dir, args.labels_dir, args.output, args.limit)


if __name__ == "__main__":
    main()
