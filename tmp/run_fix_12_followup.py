# -*- coding: utf-8 -*-
"""Follow-up residual gates using the ablated palp5 specialist."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_drop_class3 as d3
import run_feature_mode_model_sweep as base
import run_fix_12 as fx
from sklearn.model_selection import StratifiedKFold

OUT = fx.OUT


def main():
    df, geo_cols, _, rad_cols = fx.build_df()
    y = df["difficulty"].to_numpy()
    n_splits, _ = base.choose_n_splits(y)
    splits4 = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(df, y))
    flat_pred, _ = fx.oof_flat4(df, y, splits4, geo_cols, rad_cols, seed=42)

    palp5 = [c for c in fx.PALP if c != "dist_to_oral_air_mm"]
    jobs = [
        ("resid_palp5_BRF7_gate0.08", palp5, "BalancedRF", fx.SEEDS, 0.08, 0.5, False),
        ("resid_palp5_BRF7_gate0.10", palp5, "BalancedRF", fx.SEEDS, 0.10, 0.5, False),
        ("resid_palp5_BRF7_gate0.15", palp5, "BalancedRF", fx.SEEDS, 0.15, 0.5, False),
        ("resid_palp5_BRF7_gate0.20", palp5, "BalancedRF", fx.SEEDS, 0.20, 0.5, False),
        ("resid_palp5_LogReg_gate0.10", palp5, "LogReg", [42], 0.10, 0.5, False),
        ("resid_core4miss_LogReg_gate0.10", fx.CORE4 + ["oral_missing"], "LogReg", [42], 0.10, 0.5, False),
        ("resid_anterior_LogReg_gate0.10", ["anterior_along_ap_mm"], "LogReg", [42], 0.10, 0.5, False),
    ]

    prev = pd.read_csv(OUT / "leaderboard_4class.csv")
    extra = []
    best = None
    if "flat_geo_rad_BalancedRF" in set(prev.tag):
        br = prev[prev.tag == "flat_geo_rad_BalancedRF"].iloc[0]
        best = (float(br["Macro-F1"]), float(br["QWK"]), -int(br["swap_12"]), "flat", flat_pred)
    if "resid_core4_LogReg_gate0.10" in set(prev.tag):
        br = prev[prev.tag == "resid_core4_LogReg_gate0.10"].iloc[0]
        key = (float(br["Macro-F1"]), float(br["QWK"]), -int(br["swap_12"]))
        if best is None or key > (best[0], best[1], best[2]):
            oof = pd.read_csv(OUT / "best_4class_oof.csv")
            best = (key[0], key[1], key[2], "resid_core4_LogReg_gate0.10", oof["y_pred"].to_numpy())

    def residual_oof(cols, model, seeds, gate, thresh, nested, _flat=flat_pred):
        # monkey-patch by rewriting local copy using same function body via temporarily
        saved = fx.flat_pred if hasattr(fx, "flat_pred") else None
        # residual_oof reads global-looking flat_pred from closure in run_fix_12.main
        # It actually uses the function's captured `flat_pred` from main() scope — not importable.
        # Re-implement thin wrapper here.
        pred = _flat.copy()
        for tr, va in splits4:
            tr12 = [i for i in tr if y[i] in (1, 2)]
            p_acc = None
            t = 0.5 if thresh is None else thresh
            for seed in seeds:
                _, pp = fx.fit_binary(
                    model, df.iloc[tr12][cols].astype(float), y[tr12],
                    df.iloc[va][cols].astype(float), seed,
                )
                p_acc = pp if p_acc is None else p_acc + pp
            pp = p_acc / len(seeds)
            pr = np.where(pp >= t, 1, 2).astype(int)
            for j, idx in enumerate(va):
                if pred[idx] in (1, 2) and abs(pp[j] - 0.5) >= gate:
                    pred[idx] = int(pr[j])
        return pred

    for tag, cols, model, seeds, gate, thresh, nested in jobs:
        print(f"{tag} ...", flush=True)
        pred = residual_oof(cols, model, seeds, gate, thresh, nested)
        row = d3.extra4(y, pred)
        row.update({"tag": tag, "kind": "residual_followup"})
        extra.append(row)
        print(
            f"  F1={row['Macro-F1']:.3f} QWK={row['QWK']:.3f} swap={row['swap_12']} "
            f"r1={row['recall_1']:.2f} r2={row['recall_2']:.2f}",
            flush=True,
        )
        key = (row["Macro-F1"], row["QWK"], -row["swap_12"])
        if best is None or key > (best[0], best[1], best[2]):
            best = (row["Macro-F1"], row["QWK"], -row["swap_12"], tag, pred)

    extra_df = pd.DataFrame(extra)
    out = pd.concat([prev, extra_df], ignore_index=True).sort_values(["Macro-F1", "QWK"], ascending=False)
    out.to_csv(OUT / "leaderboard_4class.csv", index=False, encoding="utf-8-sig")
    if best is not None and best[3] not in set(prev.tag):
        d3.plot_cm4(y, best[4], f"{best[3]}  (n={len(df)})", OUT / "best_4class_confusion")
        pd.DataFrame({"case_id": df["case_id"], "y_true": y, "y_pred": best[4]}).to_csv(
            OUT / "best_4class_oof.csv", index=False, encoding="utf-8-sig"
        )
        summary = json.loads((OUT / "best_summary.json").read_text(encoding="utf-8"))
        summary.update({
            "best_4class_tag": best[3],
            "best_4class_macro_f1": best[0],
            "best_4class_qwk": best[1],
        })
        (OUT / "best_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("BEST", best[3], "F1", best[0])
    print(out[["tag", "Macro-F1", "QWK", "swap_12", "recall_1", "recall_2"]].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
