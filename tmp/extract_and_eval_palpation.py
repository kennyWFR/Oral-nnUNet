# -*- coding: utf-8 -*-
"""Extract palpation/skin features and test whether they help 1 vs 2."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "test"))
import run_difficulty_optimization_sweep as opt
import run_drop_class3 as d3
import run_feature_mode_model_sweep as base

from extract_submandibular_roi import load_landmarks
import importlib.util

ROOT = base.PROJECT
spec = importlib.util.spec_from_file_location("palp", ROOT / "scripts" / "结石扪及深度.py")
palp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(palp)

GEO_CSV = ROOT / "test" / "difficulty_model_trial" / "scored_single_stone_geometry.csv"
LABELS = ROOT / "nnUNet_raw" / "Dataset001_XXY" / "labels_cleaned"
LANDMARK = ROOT / "asset" / "病历号"
OUT = ROOT / "test" / "difficulty_model_trial" / "exp_palpation_12"
NEW_COLS = palp.PALPATION_FIELDS
base.DIFFICULTY_FILE = ROOT / "asset" / "难度评分_模型识别单结石"


def extract_one(cid: str) -> dict:
    lp = LABELS / f"image_{cid}.nii.gz"
    if not lp.is_file():
        raise FileNotFoundError(lp)
    lab = nib.load(str(lp))
    data = np.rint(lab.get_fdata()).astype(np.uint8)
    stone = data == 1
    if not stone.any():
        raise RuntimeError("no stone")
    labeled, n = ndimage.label(stone)
    # largest CC if model said single but fragments exist
    sizes = ndimage.sum(stone, labeled, range(1, n + 1))
    sid = int(np.argmax(sizes)) + 1
    centroid = np.argwhere(labeled == sid).astype(np.float64).mean(axis=0)
    left, right, chin = load_landmarks(LANDMARK, cid)
    affine = lab.affine
    loc = palp.local_position_features(affine, centroid, left, right, chin)
    ct_path = palp.find_ct_path(cid)
    if ct_path is None:
        raise RuntimeError("no CT")
    ct_img = nib.load(str(ct_path))
    if ct_img.shape[:3] != lab.shape[:3]:
        raise RuntimeError(f"shape mismatch ct{ct_img.shape} lab{lab.shape}")
    ct = np.asarray(ct_img.get_fdata(), dtype=np.float32)
    factor = 2
    ct_ds = ct[::factor, ::factor, ::factor]
    aff_ds = affine.copy()
    aff_ds[:3, :3] = affine[:3, :3] * factor
    maps = palp.build_air_maps(
        ct_ds, aff_ds, left / factor, right / factor, chin / factor, centroid / factor
    )
    feat = palp.palpation_at_centroid(
        maps, centroid / factor, aff_ds, left / factor, right / factor, chin / factor
    )
    feat["n_oral"] = maps["n_oral"]
    feat.update(loc)
    return feat


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    geo = pd.read_csv(GEO_CSV)
    geo["case_id"] = geo["case_id"].astype(str)
    scores = base.load_scores()
    rows = []
    for i, cid in enumerate(geo["case_id"], start=1):
        try:
            feat = extract_one(cid)
            feat["case_id"] = cid
            rows.append(feat)
            print(
                f"[{i}/{len(geo)}] OK {cid} skin={feat['dist_to_skin_mm']:.1f} "
                f"oral={feat['dist_to_oral_air_mm']:.1f} n_oral={feat['n_oral']}",
                flush=True,
            )
        except Exception as exc:
            print(f"[{i}/{len(geo)}] FAIL {cid} {exc}", flush=True)
            rows.append({"case_id": cid, **palp.empty_palpation(), "n_oral": 0})

    extra = pd.DataFrame(rows)
    extra.to_csv(OUT / "palpation_features.csv", index=False, encoding="utf-8-sig")
    merged = geo.drop(columns=[c for c in NEW_COLS if c in geo.columns], errors="ignore")
    merged = merged.merge(extra[["case_id"] + NEW_COLS], on="case_id", how="left")
    merged.to_csv(GEO_CSV, index=False, encoding="utf-8-sig")

    df = merged.copy()
    df["difficulty"] = df["case_id"].map(scores)
    df = df[df["difficulty"].isin([1, 2, 4, 5])].reset_index(drop=True)
    print("\n=== 1 vs 2 新特征分布 ===", flush=True)
    for col in NEW_COLS:
        print(col)
        for lab, g in df[df.difficulty.isin([1, 2])].groupby("difficulty"):
            v = g[col].dropna()
            print(f"  {int(lab)} n={len(v)} med={v.median():.2f} [{v.quantile(0.25):.2f},{v.quantile(0.75):.2f}]")

    # evaluate
    rad = pd.read_csv(base.RAD_CSV)
    rad = rad[(rad["radiomics_status"] == "ok") & (rad["stone_count_in_image"] == 1)].copy()
    rad["case_id"] = rad["image_id"].astype(str).str.replace("^image_", "", regex=True)
    rad_cols = [c for c in rad.columns if c not in base.META and c not in base.GEO_FEATURE_COLS and c not in NEW_COLS]
    df = df.merge(rad[["case_id", "stone_id"] + rad_cols], on=["case_id", "stone_id"], how="inner")
    df = df[df["difficulty"].notna()].reset_index(drop=True)
    y = df["difficulty"].astype(int).to_numpy()

    old_geo = [c for c in base.GEO_FEATURE_COLS if c in df.columns]
    new_geo = old_geo + [c for c in NEW_COLS if c in df.columns]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = []
    # 4-class
    for tag, cols in (("old", old_geo), ("old+palp", new_geo)):
        pred = opt.oof_flat(df, y, skf, cols, rad_cols, "geo_rad", "BalancedRF", opt.DEFAULT_PARAMS["BalancedRF"])
        row = d3.extra4(y, pred)
        row.update({"tag": f"4class_{tag}", "n": len(df)})
        results.append(row)
        d3.COHORT = tag
        d3.plot_cm4(y, pred, f"模型单结石无3 · {tag} · BalancedRF (n={len(df)})", OUT / f"cm4_{tag.replace('+','')}")
        print(f"4class {tag}: F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} r1={row['recall_1']:.2f} r2={row['recall_2']:.2f}", flush=True)

    # 1 vs 2 only
    m12 = np.isin(y, [1, 2])
    df12 = df.loc[m12].reset_index(drop=True)
    y12 = df12["difficulty"].to_numpy()
    skf12 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tag, cols in (("old", old_geo), ("palp_only", list(NEW_COLS)), ("old+palp", new_geo)):
        pred = opt.oof_flat(df12, y12, skf12, cols, rad_cols, "geo_only", "BalancedRF", opt.DEFAULT_PARAMS["BalancedRF"])
        acc = float((pred == y12).mean())
        f1 = float(f1_score(y12, pred, average="macro"))
        cm = confusion_matrix(y12, pred, labels=[1, 2])
        results.append({"tag": f"1vs2_{tag}", "acc": acc, "Macro-F1": f1, "n": len(y12)})
        print(f"1vs2 {tag}: acc={acc:.3f} macroF1={f1:.3f} cm={cm.tolist()}", flush=True)

    pd.DataFrame(results).to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    print("wrote", OUT, "and updated", GEO_CSV)


if __name__ == "__main__":
    main()
