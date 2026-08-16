"""
使用 PyRadiomics 提取 Dataset001_XXY 每颗结石（label=1 连通域）的影像组学特征。

默认：Original + Wavelet + LoG，全部特征类，binWidth=25。
输出 CSV 含 image_id、stone_id、质心体素坐标及全部组学特征。

推荐 Python（Windows 预编译 PyRadiomics）：
  C:\\Users\\Junbo\\miniconda3\\envs\\pyrad39\\python.exe

试跑：
  python scripts/结石影像组学.py --limit 2
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from radiomics import featureextractor
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGES_DIR = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY" / "imagesTr"
DEFAULT_LABELS_DIR = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY" / "labelsTr_cleaned"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY" / "stone_radiomics_features.csv"
STONE_LABEL = 1

META_COLUMNS = [
    "image_id",
    "stone_id",
    "stone_count_in_image",
    "centroid_i",
    "centroid_j",
    "centroid_k",
    "volume_voxels",
    "radiomics_status",
]

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def case_id_from_image(path: Path) -> str:
    name = path.name
    if name.endswith("_0000.nii.gz"):
        return name[:-12]
    if name.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def case_id_from_label(path: Path) -> str:
    name = path.name
    return name[:-7] if name.endswith(".nii.gz") else path.stem


def build_image_index(images_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(images_dir.glob("*.nii.gz")):
        index[case_id_from_image(path)] = path
    return index


def build_label_index(labels_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in sorted(labels_dir.glob("*.nii.gz")):
        index[case_id_from_label(path)] = path
    return index


def build_extractor() -> featureextractor.RadiomicsFeatureExtractor:
    settings = {
        "binWidth": 25,
        "label": 1,
        "geometryTolerance": 1e-6,
        "correctMask": True,
    }
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.enableAllFeatures()
    extractor.enableImageTypeByName("Original")
    extractor.enableImageTypeByName("Wavelet")
    # LoG 必须显式指定 sigma（单位 mm），否则不会产出 LoG 特征
    extractor.enableImageTypeByName("LoG", customArgs={"sigma": [1.0, 2.0, 3.0, 4.0, 5.0]})
    return extractor


def centroid_voxel_indices(component_mask_nib_order: np.ndarray) -> tuple[float, float, float]:
    """质心体素坐标 (i, j, k)，与 NIfTI 数组维度 0/1/2 一致。"""
    coords = np.argwhere(component_mask_nib_order)
    if coords.size == 0:
        return float("nan"), float("nan"), float("nan")
    centroid = coords.mean(axis=0)
    return float(centroid[0]), float(centroid[1]), float(centroid[2])


def sitk_mask_from_component(label_sitk: sitk.Image, component_mask_zyx: np.ndarray) -> sitk.Image:
    mask_sitk = sitk.GetImageFromArray(component_mask_zyx.astype(np.uint8))
    mask_sitk.CopyInformation(label_sitk)
    return mask_sitk


def extract_case_features(
    case_id: str,
    image_path: Path,
    label_path: Path,
    extractor: featureextractor.RadiomicsFeatureExtractor,
) -> tuple[list[dict], list[str]]:
    image_sitk = sitk.ReadImage(str(image_path))
    label_sitk = sitk.ReadImage(str(label_path))

    if image_sitk.GetSize() != label_sitk.GetSize():
        raise ValueError(f"{case_id}: CT 与 mask 尺寸不一致")

    label_zyx = sitk.GetArrayFromImage(label_sitk)
    label_ijk = np.transpose(label_zyx, (2, 1, 0))  # 转为 i,j,k 与 nib 维度一致便于记录质心

    stone_mask_ijk = label_ijk == STONE_LABEL
    if not stone_mask_ijk.any():
        logger.info("%s: 无结石，跳过", case_id)
        return [], []

    labeled_ijk, stone_count = ndimage.label(stone_mask_ijk)
    rows: list[dict] = []
    feature_names: list[str] = []

    for stone_id in range(1, stone_count + 1):
        component_ijk = labeled_ijk == stone_id
        ci, cj, ck = centroid_voxel_indices(component_ijk)
        volume_voxels = int(component_ijk.sum())

        component_zyx = np.transpose(component_ijk, (2, 1, 0))
        mask_sitk = sitk_mask_from_component(label_sitk, component_zyx)

        row = {
            "image_id": case_id,
            "stone_id": stone_id,
            "stone_count_in_image": stone_count,
            "centroid_i": round(ci, 3),
            "centroid_j": round(cj, 3),
            "centroid_k": round(ck, 3),
            "volume_voxels": volume_voxels,
            "radiomics_status": "ok",
        }

        try:
            result = extractor.execute(image_sitk, mask_sitk, label=1)
            for key, value in result.items():
                if key.startswith("diagnostics_"):
                    continue
                if key not in feature_names:
                    feature_names.append(key)
                row[key] = float(value) if value is not None else ""
        except Exception as exc:
            logger.warning("%s stone %s 提取失败: %s", case_id, stone_id, exc)
            row["radiomics_status"] = f"error: {exc}"

        rows.append(row)

    return rows, feature_names


def process_dataset(
    images_dir: Path,
    labels_dir: Path,
    output_csv: Path,
    limit: int | None = None,
) -> None:
    images_dir = images_dir.resolve()
    labels_dir = labels_dir.resolve()
    output_csv = output_csv.resolve()

    image_index = build_image_index(images_dir)
    label_index = build_label_index(labels_dir)
    case_ids = sorted(set(image_index) & set(label_index))

    missing_images = sorted(set(label_index) - set(image_index))
    missing_labels = sorted(set(image_index) - set(label_index))
    if missing_images:
        logger.warning("有 mask 无 CT，将跳过: %s", ", ".join(missing_images))
    if missing_labels:
        logger.warning("有 CT 无 mask，将跳过: %s", ", ".join(missing_labels))

    if limit is not None:
        case_ids = case_ids[:limit]
        logger.info("试跑模式：仅处理前 %d 例", limit)

    extractor = build_extractor()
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
    logger.info("病例数: %d", len(case_ids))
    logger.info("结石行数: %d (成功 %d)", len(all_rows), ok_rows)
    logger.info("特征列数: %d", len(all_feature_names))
    logger.info("CSV: %s", output_csv)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="提取结石 PyRadiomics 特征")
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--limit", type=int, default=None, help="试跑：仅处理前 N 例")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    process_dataset(args.images_dir, args.labels_dir, args.output, args.limit)


if __name__ == "__main__":
    main()
