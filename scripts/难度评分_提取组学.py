"""
仅为「有难度分的单结石」提取结石组学（供 pyrad39 环境，不依赖 pandas）。

读取: test/difficulty_model_trial/single_stone_with_difficulty.csv
写入: test/difficulty_model_trial/scored_single_stone_radiomics.csv
失败: test/difficulty_model_trial/radiomics_failures.csv

用法:
  C:\\Users\\Junbo\\miniconda3\\envs\\pyrad39\\python.exe scripts/难度评分_提取组学.py
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "nnUNet_raw" / "Dataset001_XXY"
LABELS_CLEANED = DATASET_DIR / "labels_cleaned"
OUT_DIR = PROJECT_ROOT / "test" / "difficulty_model_trial"
CASE_LIST = OUT_DIR / "single_stone_with_difficulty.csv"
GEO_CSV = OUT_DIR / "scored_single_stone_geometry.csv"
RAD_CSV = OUT_DIR / "scored_single_stone_radiomics.csv"
FAIL_CSV = OUT_DIR / "radiomics_failures.csv"


def load_rad_mod():
    path = PROJECT_ROOT / "scripts" / "结石影像组学.py"
    spec = importlib.util.spec_from_file_location("stone_rad", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def case_id_from_image(path: Path) -> str:
    name = path.name
    if name.endswith("_0000.nii.gz"):
        return name[: -len("_0000.nii.gz")].replace("image_", "")
    if name.startswith("image_") and name.endswith(".nii.gz"):
        return name[len("image_") : -len(".nii.gz")]
    return path.stem


def build_image_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for folder in (DATASET_DIR / "imagesTr", DATASET_DIR / "imagesTest"):
        for path in folder.glob("*.nii.gz"):
            index[case_id_from_image(path)] = path
    return index


def read_case_ids() -> list[str]:
    # 优先几何成功名单
    if GEO_CSV.exists():
        with GEO_CSV.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = [r["case_id"].strip() for r in rows if r.get("case_id")]
        if ids:
            return ids
    with CASE_LIST.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["case_id"].strip() for r in rows if r.get("case_id")]


def existing_ok_ids() -> set[str]:
    if not RAD_CSV.exists():
        return set()
    with RAD_CSV.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = set()
    for r in rows:
        if r.get("radiomics_status") != "ok":
            continue
        cid = (r.get("case_id") or "").strip()
        if not cid:
            img = (r.get("image_id") or "").strip()
            cid = img.replace("image_", "") if img.startswith("image_") else img
        if cid:
            out.add(cid)
    return out


def load_existing_rows() -> tuple[list[dict], list[str]]:
    if not RAD_CSV.exists():
        return [], []
    with RAD_CSV.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    feat = [c for c in fieldnames if c not in rad_mod_meta()]
    return rows, feat


def rad_mod_meta() -> set[str]:
    return {
        "image_id",
        "stone_id",
        "stone_count_in_image",
        "centroid_i",
        "centroid_j",
        "centroid_k",
        "volume_voxels",
        "radiomics_status",
        "case_id",
    }


def main():
    only_missing = "--only-missing" in sys.argv
    rad_mod = load_rad_mod()
    extractor = rad_mod.build_extractor()
    image_index = build_image_index()
    case_ids = read_case_ids()
    existing_rows, existing_feat = load_existing_rows() if only_missing else ([], [])
    if only_missing:
        done = existing_ok_ids()
        case_ids = [c for c in case_ids if c not in done]
        print(f"已有组学 ok={len(done)}，本次补提 {len(case_ids)}", flush=True)
    else:
        print(f"待提取组学病例: {len(case_ids)}", flush=True)

    all_rows: list[dict] = list(existing_rows) if only_missing else []
    all_feat: list[str] = list(existing_feat)
    failures: list[dict] = []

    for i, cid in enumerate(case_ids, start=1):
        img_path = image_index.get(cid)
        label_path = LABELS_CLEANED / f"image_{cid}.nii.gz"
        image_key = f"image_{cid}"
        print(f"[{i}/{len(case_ids)}] {cid}", flush=True)
        if img_path is None:
            failures.append({"case_id": cid, "reason": "无 CT"})
            continue
        if not label_path.exists():
            failures.append({"case_id": cid, "reason": "无清洗标签"})
            continue
        try:
            rows, feats = rad_mod.extract_case_features(
                image_key, img_path, label_path, extractor
            )
            rows = [r for r in rows if int(r.get("stone_count_in_image", 0)) == 1]
            if not rows:
                failures.append({"case_id": cid, "reason": "非单结石"})
                continue
            if rows[0].get("radiomics_status") != "ok":
                failures.append(
                    {"case_id": cid, "reason": str(rows[0].get("radiomics_status"))}
                )
            for name in feats:
                if name not in all_feat:
                    all_feat.append(name)
            all_rows.extend(rows)
        except Exception as exc:
            failures.append({"case_id": cid, "reason": str(exc)})
            print(f"  FAIL: {exc}", flush=True)

    cols = rad_mod.META_COLUMNS + sorted(all_feat)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with RAD_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    with FAIL_CSV.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "reason"])
        writer.writeheader()
        writer.writerows(failures)

    ok = sum(1 for r in all_rows if r.get("radiomics_status") == "ok")
    print(f"组学完成: rows={len(all_rows)} ok={ok} fail={len(failures)}", flush=True)
    print(f"CSV: {RAD_CSV}", flush=True)


if __name__ == "__main__":
    main()
