"""
02_load_explore.py
--------------------
Step 2 — Merge the 12 Jain et al. (2017) biophysical assays into one table
(137 antibodies × 12 real experimental measurements), then build a composite
binary developability label from them.

WHY BUILD A LABEL RATHER THAN USE ONE THAT'S HANDED TO US:
The original plan's dataset (TDC's SAbDab_Chen) ships with a pre-computed
"DI" (developability index) label from a proprietary industrial pipeline —
useful, but opaque; you can't see how it was derived. Jain et al.'s 12 raw
assays let us build the same kind of composite label transparently, using
the same logic the field's own guideline paper (TAP, Raybould et al. 2019)
uses: flag antibodies whose values are outliers (worst decile) on each
assay, then treat "developable" as having a low overall flag burden.

METHOD:
  1. Standardize each assay to a z-score (mean 0, std 1) across the 137
     antibodies, so all 12 assays — measured in wildly different units
     (nm, °C, mg/L, a 0-1 score) — become comparable.
  2. Flip the sign on assays where HIGHER is favorable (SGAC-SINS, HEK
     Titer, Tm), so that after this step, a HIGHER z-score always means
     MORE liability-prone, consistently across all 12 assays.
  3. Average the 12 flipped z-scores into one composite "risk score" per
     antibody.
  4. Label the best (lowest-risk) 20% of antibodies as developable (1);
     the remaining 80% as flagged / potential liability (0) — the same
     20/80 threshold convention TDC's own SAbDab_Chen dataset uses, kept
     here for consistency with the wider field's practice.
"""

import os
import pandas as pd
import numpy as np

DATA = "data"

# (local filename, assay short name, direction: "low"=lower-is-better, "high"=higher-is-better)
ASSAYS = [
    ("HIC.csv",      "HIC",      "low"),
    ("ACSINS.csv",   "ACSINS",   "low"),
    ("CSIBLI.csv",   "CSIBLI",   "low"),
    ("SAS.csv",      "SAS",      "low"),
    ("SGACSINS.csv", "SGACSINS", "high"),
    ("HEK.csv",      "HEK",      "high"),
    ("BVPELISA.csv", "BVPELISA", "low"),
    ("CICRT.csv",    "CICRT",    "low"),
    ("ELISA.csv",    "ELISA",    "low"),
    ("PSR.csv",      "PSR",      "low"),
    ("SMACRT.csv",   "SMACRT",   "low"),
    ("Tm.csv",       "Tm",       "high"),
]

print("Loading 12 biophysical assay files...")
merged = None
for filename, assay, direction in ASSAYS:
    df = pd.read_csv(os.path.join(DATA, filename))
    # The 3rd column is the assay value (2nd-to-last before "fitness"); grab
    # it by position since the exact column header text varies per assay
    # (e.g. "HIC Retention Time (Min)a") and rename to the short assay code.
    value_col = df.columns[2]
    df = df[["heavy", "light", value_col]].rename(columns={value_col: assay})

    if merged is None:
        merged = df
    else:
        merged = merged.merge(df, on=["heavy", "light"], how="inner")

print(f"Merged dataset: {merged.shape[0]} antibodies × {len(ASSAYS)} assays")
assert merged.shape[0] == 137, "Expected all 137 antibodies to merge cleanly across all 12 assays"

# ── Build the composite developability label ─────────────────────────────────
print("\nStandardizing each assay and orienting so higher = more risk...")
risk_cols = []
for filename, assay, direction in ASSAYS:
    z = (merged[assay] - merged[assay].mean()) / merged[assay].std()
    if direction == "high":
        z = -z   # flip sign so higher z always means worse/riskier
    merged[f"{assay}_risk_z"] = z
    risk_cols.append(f"{assay}_risk_z")

merged["composite_risk_score"] = merged[risk_cols].mean(axis=1)

# Bottom 20% by risk score (i.e. the 20% with the LOWEST/best composite
# risk) are labeled developable = 1; the rest = 0.
threshold = merged["composite_risk_score"].quantile(0.20)
merged["Y"] = (merged["composite_risk_score"] <= threshold).astype(int)

merged["antibody_id"] = [f"ab_{i:03d}" for i in range(len(merged))]

# Save the clean merged dataset (drop intermediate per-assay z-score columns
# from the saved file, but keep the raw assay values + composite score + label)
output_cols = ["antibody_id", "heavy", "light"] + [a for _, a, _ in ASSAYS] + ["composite_risk_score", "Y"]
merged[output_cols].to_csv(f"{DATA}/developability_merged.csv", index=False)

# ── Explore ────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Merged Developability Dataset")
print("=" * 60)
print(merged[["antibody_id", "HIC", "ACSINS", "HEK", "Tm", "composite_risk_score", "Y"]].head(5).to_string())

print(f"\nLabel distribution:")
print(merged["Y"].value_counts().rename({1: "Developable", 0: "Flagged/risk"}).to_string())
print(f"Developable rate: {merged['Y'].mean():.1%}")

print(f"\nSequence length check:")
print(f"  Heavy chain length: {merged['heavy'].str.len().min()}-{merged['heavy'].str.len().max()} aa "
      f"(mean {merged['heavy'].str.len().mean():.0f})")
print(f"  Light chain length: {merged['light'].str.len().min()}-{merged['light'].str.len().max()} aa "
      f"(mean {merged['light'].str.len().mean():.0f})")

print(f"\n✓ Saved to {DATA}/developability_merged.csv")
print("  Proceed to 03_train_model.py")
