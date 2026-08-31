# -*- coding: utf-8 -*-
"""Compute Dice / IoU / HD95 for stone & gland on fold_0 validation, export PPT table."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import binary_erosion, generate_binary_structure
from scipy.spatial import cKDTree

PROJECT = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet")
SUMMARY = (
    PROJECT
    / "nnUNet_results"
    / "Dataset001_XXY"
    / "nnUNetTrainer__nnUNetPlans__3d_fullres"
    / "fold_0"
    / "validation"
    / "summary.json"
)
OUT = Path(r"C:\Users\Junbo\Desktop\0830 ppt图片")
DATA = PROJECT / "test" / "difficulty_model_trial" / "ppt_data"

LABELS = {1: "结石", 2: "腺体"}
HEADER = "#7EB6D9"
ROW_A = "#EEF4F8"
ROW_B = "#FFFFFF"
EDGE = "#C5D0DC"
INK = "#1B2A3A"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def surface_points(mask: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros((0, 3), dtype=float)
    footprint = generate_binary_structure(3, 1)
    eroded = binary_erosion(mask, structure=footprint, border_value=0)
    surface = mask & ~eroded
    if not surface.any():
        surface = mask
    idx = np.argwhere(surface)
    return idx.astype(float) * spacing


def hd95_mm(ref: np.ndarray, pred: np.ndarray, spacing: np.ndarray) -> float:
    if not ref.any() and not pred.any():
        return 0.0
    if not ref.any() or not pred.any():
        return float("nan")
    a = surface_points(ref, spacing)
    b = surface_points(pred, spacing)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    d_ab = cKDTree(b).query(a, k=1)[0]
    d_ba = cKDTree(a).query(b, k=1)[0]
    return float(np.percentile(np.concatenate([d_ab, d_ba]), 95))


def load_zyx(path: str):
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img)
    spacing = np.array(img.GetSpacing(), dtype=float)[::-1]
    return arr.astype(np.int32), spacing


def compute_rows() -> pd.DataFrame:
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    rows = []
    for case in summary["metric_per_case"]:
        ref_path = case["reference_file"]
        pred_path = case["prediction_file"]
        ref, spacing = load_zyx(ref_path)
        pred, _ = load_zyx(pred_path)
        cid = Path(pred_path).name.replace(".nii.gz", "")
        for lab, name in LABELS.items():
            m = case["metrics"][str(lab)]
            rows.append({
                "case_id": cid,
                "label": lab,
                "结构": name,
                "Dice": float(m["Dice"]),
                "IoU": float(m["IoU"]),
                "HD95_mm": hd95_mm(ref == lab, pred == lab, spacing),
            })
            print(f"  {cid} {name} Dice={m['Dice']:.3f} IoU={m['IoU']:.3f} HD95={rows[-1]['HD95_mm']:.2f}", flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name in ("结石", "腺体"):
        sub = df[df["结构"] == name]
        rows.append({
            "结构": name,
            "Dice": float(sub["Dice"].mean()),
            "IoU": float(sub["IoU"].mean()),
            "HD95_mm": float(sub["HD95_mm"].median()),
            "Dice_sd": float(sub["Dice"].std(ddof=1)),
            "IoU_sd": float(sub["IoU"].std(ddof=1)),
            "HD95_mm_mean": float(sub["HD95_mm"].mean()),
        })
    return pd.DataFrame(rows)


def plot_table(agg: pd.DataFrame, stem: Path) -> None:
    col_labels = ["", "Dice 系数", "IoU", "HD95 (mm)"]
    cell = []
    for name in ("结石", "腺体"):
        r = agg[agg["结构"] == name].iloc[0]
        cell.append([
            name,
            f"{r['Dice']:.3f}",
            f"{r['IoU']:.3f}",
            f"{r['HD95_mm']:.2f}",
        ])
    fig, ax = plt.subplots(figsize=(6.4, 1.7))
    ax.axis("off")
    table = ax.table(cellText=cell, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.15, 1.7)
    dice_col = 1
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor(EDGE)
        cell_obj.set_linewidth(0.6)
        cell_obj.PAD = 0.04
        if row == 0:
            cell_obj.set_facecolor(HEADER)
            cell_obj.set_text_props(weight="bold", color="white")
        else:
            cell_obj.set_facecolor(ROW_A if row % 2 else ROW_B)
            cell_obj.set_text_props(color=INK)
            if col == 0 or col == dice_col:
                cell_obj.set_text_props(weight="bold", color=INK)
    fig.savefig(stem.with_suffix(".png"), facecolor="white")
    plt.close(fig)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    per_case = DATA / "分割_Dice_IoU_HD95_逐例.csv"
    if per_case.exists() and "--recompute" not in sys.argv:
        df = pd.read_csv(per_case)
        print("reuse", per_case, flush=True)
    else:
        print("computing HD95 on fold_0 validation n=13", flush=True)
        df = compute_rows()
        df.to_csv(per_case, index=False, float_format="%.6f", encoding="utf-8-sig")
    agg = summarize(df)
    agg.to_csv(DATA / "分割_Dice_IoU_HD95_汇总.csv", index=False, float_format="%.6f", encoding="utf-8-sig")
    meta = {
        "n_val_cases": int(df["case_id"].nunique()),
        "source_summary": str(SUMMARY),
        "Dice_IoU": "mean of per-case values",
        "HD95": "median of per-case bidirectional surface HD95, mm",
        "summary": agg.to_dict(orient="records"),
    }
    (DATA / "分割_Dice_IoU_HD95_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_table(agg, OUT / "分割指标_Dice_IoU_HD95")
    print(agg.to_string(index=False))
    print("wrote", OUT / "分割指标_Dice_IoU_HD95.png")


if __name__ == "__main__":
    main()
