# -*- coding: utf-8 -*-
"""Re-extract geometry for all scored single-stone cases after distance redefinition."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GEO_CSV = ROOT / "test" / "difficulty_model_trial" / "scored_single_stone_geometry.csv"
LABELS = ROOT / "nnUNet_raw" / "Dataset001_XXY" / "labels_cleaned"

sys.path.insert(0, str(ROOT / "test"))
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("combined", ROOT / "scripts" / "结石综合特征.py")
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

old = pd.read_csv(GEO_CSV)
old["case_id"] = old["case_id"].astype(str)
ids = old["case_id"].tolist()
print(f"re-extract geometry n={len(ids)}", flush=True)

rows = []
fails = []
for i, cid in enumerate(ids, start=1):
    lp = LABELS / f"image_{cid}.nii.gz"
    try:
        case_rows = mod.analyze_case(lp)
        if len(case_rows) != 1:
            fails.append((cid, f"n_stone={len(case_rows)}"))
            print(f"[{i}/{len(ids)}] FAIL {cid} n={len(case_rows)}", flush=True)
            continue
        for r in case_rows:
            r["image_id"] = f"image_{cid}"
        rows.extend(case_rows)
        print(f"[{i}/{len(ids)}] OK {cid} dist={case_rows[0].get('extraction_distance_mm')} rel={case_rows[0].get('relation')}", flush=True)
    except Exception as exc:
        fails.append((cid, str(exc)))
        print(f"[{i}/{len(ids)}] FAIL {cid} {exc}", flush=True)

new = pd.DataFrame(rows)
for c in old.columns:
    if c not in new.columns:
        new[c] = ""
new = new[old.columns]
new.to_csv(GEO_CSV, index=False, encoding="utf-8-sig")
print(f"wrote {len(new)} rows fails={fails}", flush=True)
print(new.groupby("relation")["extraction_distance_mm"].describe().round(2).to_string())
