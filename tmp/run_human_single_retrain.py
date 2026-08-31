# -*- coding: utf-8 -*-
"""Retrain difficulty models on human-confirmed single-stone cases."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_difficulty_optimization_sweep as opt
import run_feature_mode_model_sweep as base

PROJECT = base.PROJECT
base.DIFFICULTY_FILE = PROJECT / "asset" / "难度评分_人工识别单结石"
base.OUT_DIR = PROJECT / "test" / "difficulty_model_trial" / "exp_human_single"


def main():
    if not base.DIFFICULTY_FILE.is_file():
        raise FileNotFoundError(base.DIFFICULTY_FILE)
    base.main()

    oof_path = base.OUT_DIR / "geo_rad_oof_predictions.csv"
    oof = __import__("pandas").read_csv(oof_path)
    y = oof["y_true"].to_numpy()
    pred = oof["BalancedRF"].to_numpy()
    row = opt.extra_metrics(y, pred)
    (base.OUT_DIR / "geo_rad_BalancedRF_extra.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"geo_rad BalancedRF QWK={row['QWK']:.3f} F1={row['Macro-F1']:.3f} "
        f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f} r3={row['recall_3']:.2f} "
        f"r4={row['recall_4']:.2f} r5={row['recall_5']:.2f} acc12={row['acc_12']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
