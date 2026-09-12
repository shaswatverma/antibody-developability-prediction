"""
03_train_model.py
-------------------
Step 3 — Train and evaluate a classifier predicting antibody developability
from sequence-derived biophysical features alone.

Baseline: Logistic Regression (interpretable, needs scaled features)
Comparison: Random Forest (no scaling needed, gives feature importance)

NOTE ON DATASET SIZE: 137 antibodies is genuinely small by ML standards —
this is a real constraint of the underlying experimental data (running 12
biophysical assays per antibody is expensive; nobody has done this on
thousands of molecules). With this little data, don't chase a leaderboard
accuracy number. What matters is whether the feature importance ranking
makes biological sense — that's the real signal of a working model here,
and the more defensible thing to discuss in an interview.
"""

import sys
import os
sys.path.append("src")
from sequence_features import featurize_dataframe

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

DATA = "data"
OUT = "outputs"
os.makedirs(f"{OUT}/figures", exist_ok=True)

print("Loading merged developability dataset...")
df = pd.read_csv(f"{DATA}/developability_merged.csv")
print(f"Antibodies: {len(df)} | Developable: {df['Y'].sum()} ({df['Y'].mean():.1%})")

print("Featurizing sequences (biophysical descriptors via Biopython)...")
X = featurize_dataframe(df, heavy_col="heavy", light_col="light")
y = df["Y"]
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ── Baseline: Logistic Regression ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("Model A — Logistic Regression")
print("=" * 60)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
logreg.fit(X_train_scaled, y_train)
logreg_probs = logreg.predict_proba(X_test_scaled)[:, 1]
logreg_preds = logreg.predict(X_test_scaled)
logreg_auc = roc_auc_score(y_test, logreg_probs)

logreg_cv_scores = cross_val_score(
    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    scaler.fit_transform(X), y, cv=cv, scoring="roc_auc"
)

print(f"Hold-out ROC-AUC: {logreg_auc:.3f}")
print(f"5-fold CV ROC-AUC: {logreg_cv_scores.mean():.3f} ± {logreg_cv_scores.std():.3f}")
print(classification_report(y_test, logreg_preds, target_names=["Flagged/risk", "Developable"], zero_division=0))

# ── Comparison: Random Forest ─────────────────────────────────────────────────
print("=" * 60)
print("Model B — Random Forest")
print("=" * 60)

rf = RandomForestClassifier(
    n_estimators=150, max_depth=8, min_samples_leaf=3,
    random_state=42, class_weight="balanced", n_jobs=-1
)
rf.fit(X_train, y_train)
rf_probs = rf.predict_proba(X_test)[:, 1]
rf_preds = rf.predict(X_test)
rf_auc = roc_auc_score(y_test, rf_probs)

rf_cv_scores = cross_val_score(
    RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=3,
                            random_state=42, class_weight="balanced", n_jobs=-1),
    X, y, cv=cv, scoring="roc_auc"
)

print(f"Hold-out ROC-AUC: {rf_auc:.3f}")
print(f"5-fold CV ROC-AUC: {rf_cv_scores.mean():.3f} ± {rf_cv_scores.std():.3f}")
print(classification_report(y_test, rf_preds, target_names=["Flagged/risk", "Developable"], zero_division=0))

# ── Comparison table ───────────────────────────────────────────────────────────
summary = pd.DataFrame({
    "Model": ["Logistic Regression", "Random Forest"],
    "Hold-out AUC": [f"{logreg_auc:.3f}", f"{rf_auc:.3f}"],
    "CV AUC (mean)": [f"{logreg_cv_scores.mean():.3f}", f"{rf_cv_scores.mean():.3f}"],
    "CV AUC (std)": [f"{logreg_cv_scores.std():.3f}", f"{rf_cv_scores.std():.3f}"],
})
summary.to_csv(f"{OUT}/model_comparison.csv", index=False)
print("\nModel Comparison:")
print(summary.to_string(index=False))

# ── Feature importance chart ──────────────────────────────────────────────────
print("\nBuilding feature importance chart...")

name_map = {
    "heavy_length": "Heavy chain length", "light_length": "Light chain length",
    "heavy_aromaticity": "Heavy aromaticity", "light_aromaticity": "Light aromaticity",
    "heavy_instability_index": "Heavy instability index", "light_instability_index": "Light instability index",
    "heavy_isoelectric_point": "Heavy isoelectric point (pI)", "light_isoelectric_point": "Light isoelectric point (pI)",
    "heavy_gravy": "Heavy hydrophobicity (GRAVY)", "light_gravy": "Light hydrophobicity (GRAVY)",
    "heavy_charge_at_ph7": "Heavy charge at pH 7", "light_charge_at_ph7": "Light charge at pH 7",
    "heavy_n_glyco_motifs": "Heavy N-glycosylation motifs", "light_n_glyco_motifs": "Light N-glycosylation motifs",
    "heavy_free_cysteines": "Heavy free cysteines", "light_free_cysteines": "Light free cysteines",
    "total_length": "Total Fv length", "charge_asymmetry": "Heavy/light charge asymmetry",
}

importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values()
display_names = [name_map.get(n, n) for n in importances.index]

def feat_color(name):
    if "gravy" in name or "aromaticity" in name:
        return "#E8A84C"    # hydrophobicity-related — amber
    elif "charge" in name or "isoelectric" in name:
        return "#5B8DB8"    # charge-related — blue
    elif "instability" in name:
        return "#C0504D"    # stability — red
    elif "glyco" in name or "cysteine" in name:
        return "#9E9AC8"    # sequence-liability motifs — purple
    else:
        return "#78B87A"    # length/size — green

colors = [feat_color(n) for n in importances.index]

fig, ax = plt.subplots(figsize=(9, 7))
fig.patch.set_facecolor("#F8F9FA")
ax.set_facecolor("#F8F9FA")

ax.barh(display_names, importances.values, color=colors, edgecolor="white", linewidth=0.8)
ax.set_xlabel("Feature importance (Gini)", fontsize=11)
ax.set_title(
    "Feature importance — antibody developability\n"
    "Random Forest, 18 biophysical sequence features",
    fontsize=12, fontweight="bold"
)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.3)

legend_handles = [
    mpatches.Patch(color="#E8A84C", label="Hydrophobicity"),
    mpatches.Patch(color="#5B8DB8", label="Charge"),
    mpatches.Patch(color="#C0504D", label="Instability index"),
    mpatches.Patch(color="#9E9AC8", label="Sequence liability motifs"),
    mpatches.Patch(color="#78B87A", label="Length/size"),
]
ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUT}/figures/feature_importance.png", dpi=150, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close()
print(f"✓ Saved {OUT}/figures/feature_importance.png")

print("\nTop 5 most important features:")
print(importances.sort_values(ascending=False).head(5).to_string())

# ── Save models ────────────────────────────────────────────────────────────────
joblib.dump(rf, f"{OUT}/developability_model.pkl")
joblib.dump(scaler, f"{OUT}/scaler.pkl")
joblib.dump(logreg, f"{OUT}/logreg_model.pkl")
print(f"\n✓ Models saved to {OUT}/")
