"""Probe whether procedure classes are separable with current geometry features."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from mord import LogisticAT
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

P = Path(r"C:\Users\Junbo\PycharmProjects\nnUNet\test\difficulty_model_trial")
geo = pd.read_csv(P / "modeling_dataset_geometry_part.csv")
if "difficulty" not in geo.columns:
    oof = pd.read_csv(P / "cv10_main_geo_stone_oof_predictions.csv")
    geo = geo.merge(oof[["case_id", "difficulty"]], on="case_id")

geo_cols = [
    c
    for c in geo.columns
    if c not in {"image_id", "case_id", "stone_id", "difficulty"}
]
X = geo[geo_cols].astype(float)
y = geo["difficulty"].astype(int).to_numpy()
print("n", len(y), "n_features", len(geo_cols), "dist", dict(sorted(Counter(y).items())))

keys = [
    "volume_mm3",
    "axis_ratio_major_minor",
    "bbox_length_z_mm",
    "min_surface_dist_voxels",
    "foot_lr_mid_offset_ratio",
    "vertical_distance_mm",
    "extraction_distance_mm",
    "sphericity",
]
keys = [k for k in keys if k in X.columns]
print("\nclass means:")
print(geo.groupby("difficulty")[keys].mean().round(3).to_string())
print("\nclass std:")
print(geo.groupby("difficulty")[keys].std().round(3).to_string())

print("\n1 vs 2 univariate separation (max(AUC,1-AUC)):")
for k in keys:
    a = geo.loc[geo.difficulty == 1, k].astype(float)
    b = geo.loc[geo.difficulty == 2, k].astype(float)
    u, pval = mannwhitneyu(a, b, alternative="two-sided")
    auc = u / (len(a) * len(b))
    auc = max(auc, 1 - auc)
    print(f"  {k}: AUC~{auc:.3f} p={pval:.3f}")

classes = np.sort(np.unique(y))


def enc(yy: np.ndarray) -> np.ndarray:
    return np.searchsorted(classes, yy)


def dec(yp: np.ndarray) -> np.ndarray:
    return classes[np.clip(np.rint(yp), 0, len(classes) - 1).astype(int)]


skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
oof_ord = np.zeros_like(y)
oof_lr = np.zeros_like(y)
oof_rf = np.zeros_like(y)
for tr, va in skf.split(X, y):
    sc = StandardScaler().fit(X.iloc[tr])
    Xtr, Xva = sc.transform(X.iloc[tr]), sc.transform(X.iloc[va])
    m = LogisticAT(alpha=1.0)
    m.fit(Xtr, enc(y[tr]))
    oof_ord[va] = dec(m.predict(Xva))
    lr = LogisticRegression(max_iter=2000, C=1.0)
    lr.fit(Xtr, y[tr])
    oof_lr[va] = lr.predict(Xva)
    rf = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced"
    )
    rf.fit(X.iloc[tr], y[tr])
    oof_rf[va] = rf.predict(X.iloc[va])


def report(name: str, pred: np.ndarray) -> None:
    acc = accuracy_score(y, pred)
    qwk = cohen_kappa_score(y, pred, weights="quadratic")
    print(f"{name}: acc={acc:.3f} qwk={qwk:.3f}")
    print(confusion_matrix(y, pred, labels=classes))


print("\nSame geo features, stratified 4-fold OOF:")
report("Ordinal LogisticAT", oof_ord)
report("Multinomial LR (linear unordered)", oof_lr)
report("RandomForest (nonlinear)", oof_rf)
print("majority baseline", accuracy_score(y, np.full_like(y, 1)))

# RF feature importance
rf_full = RandomForestClassifier(
    n_estimators=500, random_state=42, class_weight="balanced"
)
rf_full.fit(X, y)
imp = pd.Series(rf_full.feature_importances_, index=geo_cols).sort_values(
    ascending=False
)
print("\nRF top-10 importances:")
print(imp.head(10).round(4).to_string())
