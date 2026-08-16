"""
难度评分全流程（方案 A）：

1. 清洗 labelsTr + labelsTest → labels_cleaned（腺体小连通域 >10000）
2. 找出单结石病例，输出：有难度分 / 无难度分 名单
3. 对有难度分的单结石：提取几何 + 结石组学（无 landmark 记入失败列表）
4. 折内组学筛选 + LogisticAT 10 折 CV，对验证折打分（OOF）

用法:
  C:\\Users\\Junbo\\miniconda3\\envs\\nnunet\\python.exe scripts/难度评分全流程.py
  # 组学需 pyradiomics 时:
  C:\\Users\\Junbo\\miniconda3\\envs\\pyrad39\\python.exe scripts/难度评分全流程.py --only-radiomics
  C:\\Users\\Junbo\\miniconda3\\envs\\nnunet\\python.exe scripts/难度评分全流程.py --skip-radiomics
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY"
IMAGES_TR = DATASET_DIR / "imagesTr"
IMAGES_TE = DATASET_DIR / "imagesTest"
LABELS_TR = DATASET_DIR / "labelsTr"
LABELS_TE = DATASET_DIR / "labelsTest"
LABELS_CLEANED = DATASET_DIR / "labels_cleaned"
DIFFICULTY_FILE = PROJECT_ROOT / "asset" / "难度评分"
LANDMARK_FILE = PROJECT_ROOT / "asset" / "病历号"
OUT_DIR = PROJECT_ROOT / "test" / "difficulty_model_trial"
GEO_CSV = OUT_DIR / "scored_single_stone_geometry.csv"
RAD_CSV = OUT_DIR / "scored_single_stone_radiomics.csv"
FAIL_CSV = OUT_DIR / "feature_extraction_failures.csv"
WITH_SCORE_CSV = OUT_DIR / "single_stone_with_difficulty.csv"
WITHOUT_SCORE_CSV = OUT_DIR / "single_stone_without_difficulty.csv"

STONE_LABEL = 1
MIN_GLAND_VOXELS = 10000


def load_module(name: str, filename: str):
    path = PROJECT_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # ensure test/ on path for landmark helpers used by 结石综合特征
    test_dir = str(PROJECT_ROOT / "test")
    if test_dir not in sys.path:
        sys.path.insert(0, test_dir)
    scripts_dir = str(PROJECT_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec.loader.exec_module(mod)
    return mod


def load_difficulty_scores(path: Path) -> dict[str, int]:
    scores: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            scores[parts[0]] = int(parts[1])
    return scores


def load_landmark_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cid = row.get("病历号", "").strip()
            if cid:
                ids.add(cid)
    return ids


def case_id_from_label(path: Path) -> str:
    name = path.name
    if name.startswith("image_") and name.endswith(".nii.gz"):
        return name[len("image_") : -len(".nii.gz")]
    return path.stem


def case_id_from_image(path: Path) -> str:
    name = path.name
    if name.endswith("_0000.nii.gz"):
        return name[: -len("_0000.nii.gz")].replace("image_", "")
    if name.startswith("image_") and name.endswith(".nii.gz"):
        return name[len("image_") : -len(".nii.gz")]
    return path.stem


def build_image_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for folder in (IMAGES_TR, IMAGES_TE):
        for path in folder.glob("*.nii.gz"):
            index[case_id_from_image(path)] = path
    return index


def clean_all_labels(clean_mod) -> None:
    LABELS_CLEANED.mkdir(parents=True, exist_ok=True)
    total_removed = 0
    n_files = 0
    for src in (LABELS_TR, LABELS_TE):
        files = sorted(src.glob("*.nii.gz"))
        print(f"清洗 {src.name}: {len(files)} → {LABELS_CLEANED}")
        for fp in files:
            stats = clean_mod.process_file(
                fp, LABELS_CLEANED / fp.name, min_voxels=MIN_GLAND_VOXELS, dry_run=False
            )
            total_removed += stats["removed_count"]
            n_files += 1
    print(f"清洗完成: {n_files} 文件, 删除小连通域 {total_removed} 个\n")


def count_stones(label_path: Path) -> int:
    data = np.rint(nib.load(str(label_path)).get_fdata()).astype(np.int16)
    _, n = ndimage.label(data == STONE_LABEL)
    return int(n)


def enumerate_single_stones(scores: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_with = []
    rows_without = []
    label_files = sorted(LABELS_CLEANED.glob("*.nii.gz"))
    for i, lp in enumerate(label_files, start=1):
        cid = case_id_from_label(lp)
        n_stone = count_stones(lp)
        if i % 10 == 0 or i == len(label_files):
            print(f"  扫描标签 [{i}/{len(label_files)}] {cid} stones={n_stone}", flush=True)
        if n_stone != 1:
            continue
        split = "Tr" if (LABELS_TR / lp.name).exists() else "Test"
        base = {
            "image_id": f"image_{cid}",
            "case_id": cid,
            "stone_count_in_image": 1,
            "split": split,
            "label_path": str(lp),
        }
        if cid in scores:
            rows_with.append({**base, "difficulty": scores[cid]})
        else:
            rows_without.append(base)
    return pd.DataFrame(rows_with), pd.DataFrame(rows_without)


def extract_geometry_for_cases(
    case_ids: list[str],
    landmark_ids: set[str],
    combined_mod,
) -> tuple[pd.DataFrame, list[dict]]:
    rows: list[dict] = []
    failures: list[dict] = []
    for cid in case_ids:
        if cid not in landmark_ids:
            failures.append(
                {
                    "case_id": cid,
                    "stage": "geometry",
                    "reason": "无 landmark（asset/病历号 中无该病历号）",
                }
            )
            continue
        label_path = LABELS_CLEANED / f"image_{cid}.nii.gz"
        if not label_path.exists():
            failures.append({"case_id": cid, "stage": "geometry", "reason": "无清洗后标签"})
            continue
        try:
            case_rows = combined_mod.analyze_case(label_path)
            # 只要单结石；若清洗后仍多结石则记录失败
            if len(case_rows) != 1:
                failures.append(
                    {
                        "case_id": cid,
                        "stage": "geometry",
                        "reason": f"期望 1 结石，得到 {len(case_rows)}",
                    }
                )
                continue
            for r in case_rows:
                r["image_id"] = f"image_{cid}"
            rows.extend(case_rows)
            print(f"  几何 OK: {cid}", flush=True)
        except Exception as exc:
            failures.append({"case_id": cid, "stage": "geometry", "reason": str(exc)})
            print(f"  几何 FAIL: {cid}: {exc}", flush=True)
    return pd.DataFrame(rows), failures


def extract_radiomics_for_cases(
    case_ids: list[str],
    image_index: dict[str, Path],
    rad_mod,
) -> tuple[pd.DataFrame, list[dict]]:
    extractor = rad_mod.build_extractor()
    all_rows: list[dict] = []
    all_feat: list[str] = []
    failures: list[dict] = []
    for i, cid in enumerate(case_ids, start=1):
        image_key = f"image_{cid}"
        # image index keys are without image_ prefix from case_id_from_image
        img_path = image_index.get(cid)
        if img_path is None:
            failures.append({"case_id": cid, "stage": "radiomics", "reason": "无 CT 图像"})
            continue
        label_path = LABELS_CLEANED / f"image_{cid}.nii.gz"
        if not label_path.exists():
            failures.append({"case_id": cid, "stage": "radiomics", "reason": "无清洗后标签"})
            continue
        print(f"  [{i}/{len(case_ids)}] 组学 {cid}")
        try:
            rows, feats = rad_mod.extract_case_features(
                image_key, img_path, label_path, extractor
            )
            # 仅保留单结石
            rows = [r for r in rows if r.get("stone_count_in_image") == 1]
            if not rows:
                failures.append(
                    {"case_id": cid, "stage": "radiomics", "reason": "非单结石或无结石"}
                )
                continue
            if rows[0].get("radiomics_status") != "ok":
                failures.append(
                    {
                        "case_id": cid,
                        "stage": "radiomics",
                        "reason": rows[0].get("radiomics_status", "error"),
                    }
                )
            for name in feats:
                if name not in all_feat:
                    all_feat.append(name)
            all_rows.extend(rows)
        except Exception as exc:
            failures.append({"case_id": cid, "stage": "radiomics", "reason": str(exc)})
            print(f"  组学 FAIL: {cid}: {exc}")

    if not all_rows:
        return pd.DataFrame(), failures
    cols = rad_mod.META_COLUMNS + sorted(all_feat)
    df = pd.DataFrame(all_rows)
    # 补齐缺失列
    for c in cols:
        if c not in df.columns:
            df[c] = ""
    return df[cols], failures


def build_model_dataset(geo_df: pd.DataFrame, rad_df: pd.DataFrame, scores: dict[str, int]) -> pd.DataFrame:
    opt = load_module("ordinal_opt", "结石难度建模_有序分类_10折CV_优化.py")
    geo = geo_df.copy()
    geo["case_id"] = geo["case_id"].astype(str)
    rad = rad_df[(rad_df["radiomics_status"] == "ok") & (rad_df["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)

    geo_cols = [c for c in opt.GEO_FEATURE_COLS if c in geo.columns]
    rad_cols = [c for c in rad.columns if c not in opt.META_COLS and c not in opt.GEO_FEATURE_COLS]

    merged = geo[["image_id", "case_id", "stone_id"] + geo_cols].merge(
        rad[["case_id", "stone_id"] + rad_cols],
        on=["case_id", "stone_id"],
        how="inner",
    )
    # image_id may duplicate after merge
    if "image_id_x" in merged.columns:
        merged["image_id"] = merged["image_id_x"]
        merged = merged.drop(columns=[c for c in merged.columns if c.startswith("image_id_")])
    merged["difficulty"] = merged["case_id"].map(scores)
    merged = merged[merged["difficulty"].notna()].copy()
    merged["difficulty"] = merged["difficulty"].astype(int)
    merged.attrs["geo_cols"] = geo_cols
    merged.attrs["rad_cols"] = rad_cols
    return merged


def parse_args():
    p = argparse.ArgumentParser(description="难度评分全流程")
    p.add_argument("--skip-clean", action="store_true")
    p.add_argument("--skip-geometry", action="store_true")
    p.add_argument("--skip-radiomics", action="store_true")
    p.add_argument("--only-radiomics", action="store_true", help="仅跑组学提取")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--splits", type=int, default=10)
    return p.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scores = load_difficulty_scores(DIFFICULTY_FILE)
    landmark_ids = load_landmark_ids(LANDMARK_FILE)
    print(f"难度标签: {len(scores)} | landmark: {len(landmark_ids)}")

    if args.only_radiomics:
        args.skip_clean = True
        args.skip_geometry = True
        args.skip_train = True

    # 1) 清洗
    if not args.skip_clean:
        clean_mod = load_module("clean_gland", "清理腺体连通域.py")
        clean_all_labels(clean_mod)
    else:
        print(f"跳过清洗，使用: {LABELS_CLEANED}")

    # 2) 单结石名单
    print("枚举单结石病例...")
    with_df, without_df = enumerate_single_stones(scores)
    list_cols = [
        "image_id",
        "case_id",
        "stone_count_in_image",
        "split",
        "label_path",
        "difficulty",
    ]
    if with_df.empty:
        with_df = pd.DataFrame(columns=list_cols)
    else:
        with_df = with_df.reindex(columns=list_cols)
    if without_df.empty:
        without_df = pd.DataFrame(columns=[c for c in list_cols if c != "difficulty"])
    else:
        without_df = without_df.reindex(columns=[c for c in list_cols if c != "difficulty"])
    with_df.to_csv(WITH_SCORE_CSV, index=False, encoding="utf-8-sig")
    without_df.to_csv(WITHOUT_SCORE_CSV, index=False, encoding="utf-8-sig")
    print(f"有难度分单结石: {len(with_df)} → {WITH_SCORE_CSV}", flush=True)
    print(f"无难度分单结石: {len(without_df)} → {WITHOUT_SCORE_CSV}", flush=True)
    if len(with_df):
        print("难度分布:\n", with_df["difficulty"].value_counts().sort_index(), flush=True)

    scored_ids = with_df["case_id"].tolist()
    all_failures: list[dict] = []

    # 3a) 几何
    if not args.skip_geometry:
        print("\n提取几何特征（仅有难度分单结石）...")
        combined_mod = load_module("combined", "结石综合特征.py")
        geo_df, geo_fail = extract_geometry_for_cases(scored_ids, landmark_ids, combined_mod)
        all_failures.extend(geo_fail)
        if len(geo_df):
            # 确保字段顺序
            fieldnames = list(combined_mod.CSV_FIELDNAMES)
            if "image_id" not in fieldnames:
                fieldnames = ["image_id"] + fieldnames
            for c in fieldnames:
                if c not in geo_df.columns:
                    geo_df[c] = ""
            geo_df[fieldnames].to_csv(GEO_CSV, index=False, encoding="utf-8-sig")
            print(f"几何行数: {len(geo_df)} → {GEO_CSV}")
        else:
            print("几何提取无成功行")
    else:
        print("跳过几何提取")
        geo_df = pd.read_csv(GEO_CSV, encoding="utf-8-sig") if GEO_CSV.exists() else pd.DataFrame()

    # 3b) 组学
    if not args.skip_radiomics:
        print("\n提取结石组学特征（仅有难度分单结石）...")
        # 几何成功的病例优先；若几何跳过则用全部 scored_ids 中有 landmark 的
        if len(geo_df):
            rad_ids = geo_df["case_id"].astype(str).tolist()
        else:
            rad_ids = [c for c in scored_ids if c in landmark_ids]
        rad_mod = load_module("stone_rad", "结石影像组学.py")
        image_index = build_image_index()
        rad_df, rad_fail = extract_radiomics_for_cases(rad_ids, image_index, rad_mod)
        all_failures.extend(rad_fail)
        if len(rad_df):
            rad_df.to_csv(RAD_CSV, index=False, encoding="utf-8-sig")
            ok_n = int((rad_df["radiomics_status"] == "ok").sum())
            print(f"组学行数: {len(rad_df)} (ok={ok_n}) → {RAD_CSV}")
        else:
            print("组学提取无成功行")
    else:
        print("跳过组学提取")
        rad_df = pd.read_csv(RAD_CSV, encoding="utf-8-sig") if RAD_CSV.exists() else pd.DataFrame()

    if all_failures:
        pd.DataFrame(all_failures).to_csv(FAIL_CSV, index=False, encoding="utf-8-sig")
        print(f"失败列表: {len(all_failures)} → {FAIL_CSV}")
    else:
        print("无特征提取失败")

    # 4) 训练
    if not args.skip_train:
        if geo_df.empty or rad_df.empty:
            raise RuntimeError("缺少几何或组学 CSV，无法训练")
        print("\n构建建模数据集并跑 10 折...")
        opt = load_module("ordinal_opt", "结石难度建模_有序分类_10折CV_优化.py")
        model_df = build_model_dataset(geo_df, rad_df, scores)
        geo_cols = model_df.attrs["geo_cols"]
        rad_cols = model_df.attrs["rad_cols"]
        print(f"建模样本: {len(model_df)}")
        print(model_df["difficulty"].value_counts().sort_index())
        model_df.to_csv(OUT_DIR / "modeling_dataset_meta.csv", index=False, encoding="utf-8-sig")
        # 只存元数据列，避免巨大组学重复
        meta_cols = ["image_id", "case_id", "stone_id", "difficulty"] + geo_cols
        model_df[meta_cols].to_csv(
            OUT_DIR / "modeling_dataset_geometry_part.csv", index=False, encoding="utf-8-sig"
        )
        opt.run_cv_geo_stone(
            model_df,
            geo_cols,
            rad_cols,
            n_splits=args.splits,
            out_prefix=f"cv{args.splits}_main_geo_stone",
        )
    else:
        print("跳过训练")

    print("\n全流程结束。")


if __name__ == "__main__":
    main()
