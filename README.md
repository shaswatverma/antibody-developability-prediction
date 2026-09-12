# Antibody Developability Prediction

> **Predict whether a therapeutic antibody is likely to be manufacturable — won't aggregate, won't be unstable, won't be hard to produce — directly from its heavy and light chain amino acid sequences.**

Therapeutic antibodies are large protein drugs, not small chemical compounds. Before a company commits to manufacturing one at scale, they need to know whether it will behave well in production: stay soluble, stay folded, express at usable levels, and avoid sticking to itself or to unrelated proteins. This bundle of manufacturing-friendliness properties is called **developability**, and it's an active area of industrial R&D at every antibody-focused pharma company. This project builds a classifier that predicts it from sequence alone — no expensive lab assay or 3D structure required.

---

## Data

**137 real, clinical-stage/FDA-approved therapeutic antibodies**, each measured across **12 real biophysical assays** by Jain et al. (2017) — *Biophysical properties of the clinical-stage antibody landscape*, PNAS. This is the single most-cited reference dataset in the antibody developability field.

Sourced from [Graylab/FLAb](https://github.com/Graylab/FLAb) (Fitness Landscapes for Antibodies), a curated open dataset collection maintained by the Gray Lab at Johns Hopkins University.

| Category | Assay | What it measures | Favorable direction |
|---|---|---|---|
| Aggregation | HIC retention time | Hydrophobic patch exposure | Lower |
| Aggregation | AC-SINS Δλmax | Self-association tendency | Lower |
| Aggregation | CSI-BLI response | Self-interaction | Lower |
| Aggregation | SAS (accelerated stability slope) | Degradation rate | Lower |
| Aggregation | SGAC-SINS AS100 | Salt tolerance before self-association | **Higher** |
| Expression | HEK titer | Production yield | **Higher** |
| Polyreactivity | BVP ELISA | Non-specific "stickiness" | Lower |
| Polyreactivity | CIC retention time | Charge-driven non-specific binding | Lower |
| Polyreactivity | ELISA polyreactivity | Non-specific antigen binding | Lower |
| Polyreactivity | PSR score | Non-specific membrane binding | Lower |
| Polyreactivity | SMAC retention time | Hydrophobic non-specific binding | Lower |
| Thermostability | Fab Tm | Thermal unfolding temperature | **Higher** |

### Why this dataset instead of the originally-planned one

The original plan called for PyTDC's `SAbDab_Chen` dataset, which ships with a pre-computed developability label from a proprietary industrial pipeline (BIOVIA Pipeline Pilot) — useful, but a black box; you can't see how the label was derived. In this environment, TDC's own hosting (Harvard Dataverse) wasn't reachable, so this project uses the field's actual underlying *experimental* data instead, and builds the composite label transparently (see Methodology below). If `pip install PyTDC` works on your machine, that dataset remains a valid alternative — same pipeline code, different label source, not directly comparable results.

---

## Methodology — Building the Composite Developability Label

Jain et al.'s 12 raw assay values, in wildly different units (nanometers, °C, mg/L, a 0–1 score), can't be compared directly. The label was built in three steps, following the same logic the field's own guideline paper (TAP, Raybould et al. 2019) uses:

1. **Standardize** each of the 12 assays to a z-score (mean 0, std 1) across the 137 antibodies.
2. **Orient consistently** — flip the sign on the 3 assays where *higher* is favorable (SGAC-SINS, HEK titer, Tm), so that after this step, a higher z-score always means *more* liability-prone, uniformly across all 12.
3. **Average** the 12 oriented z-scores into one composite risk score per antibody, then label the best (lowest-risk) 20% as `developable = 1` and the remaining 80% as `flagged/risk = 0` — the same 20/80 threshold convention TDC's own SAbDab_Chen dataset uses.

**Result: 28 developable / 109 flagged (20.4% positive class)** — consistent with the target split by construction.

---

## Sequence Features (18 total, via Biopython)

Each antibody has two chains — heavy and light — each just a sequence of amino acid letters. Every feature below is computed independently per chain (`heavy_*` / `light_*`), plus 2 features capturing heavy/light interplay:

| Feature | What it captures |
|---|---|
| Length | Chain size |
| Aromaticity | Fraction of aromatic residues (Phe/Trp/Tyr) |
| Instability index | Predicted *in vitro* stability (empirical formula from Guruprasad et al. 1990) |
| Isoelectric point (pI) | pH at which the chain has zero net charge |
| GRAVY | Grand Average of Hydropathy — overall hydrophobicity |
| Charge at pH 7 | Net charge under physiological conditions |
| N-glycosylation motifs | Count of N-X-S/T sequence patterns (unintended glycosylation is a known liability) |
| Free cysteines | Unpaired cysteines can cause unwanted disulfide bonding |
| Total Fv length *(combined)* | Heavy + light chain length together |
| Charge asymmetry *(combined)* | `\|heavy charge − light charge\|` — the sequence-level analog of TAP's "Fv charge symmetry" developability guideline |

---

## Results

| Model | Hold-out AUC | 5-fold CV AUC |
|---|---|---|
| Logistic Regression | 0.576 | 0.604 ± 0.126 |
| Random Forest | 0.606 | 0.602 ± 0.044 |

**Figure — Feature importance, Random Forest**

![Feature Importance](outputs/figures/feature_importance.png)

**Honest read of these numbers:** an AUC around 0.60 is modest — barely better than a coin flip, let alone a strong classifier. This isn't a coding bug; **137 antibodies is a genuinely tiny dataset** by machine learning standards (running 12 biophysical assays per antibody is expensive lab work — nobody has done this on thousands of molecules), and published papers using this exact dataset report similarly modest sequence-only predictive power. What matters more here is whether the model learned *real biology* rather than noise, and the feature importance ranking answers that convincingly: **heavy/light instability index and aromaticity dominate** — hydrophobic, aromatic-residue-rich sequences with poor predicted stability driving the top signal, matching the field's own published finding that *"charge and hydrophobicity are key features"* in sequence-based developability models (Waibl et al., PeerJ 2019, using this same Jain137 dataset). The two structurally-engineered-out liabilities — free cysteines and N-glycosylation motifs — show essentially zero importance, which also makes sense: modern therapeutic antibodies are deliberately engineered to avoid both, so there's little variance left in a clinical-stage-only dataset for a model to learn from.

---

## Sanity Check — Real Approved Drugs

| Antibody | Developability probability | Assessment |
|---|---|---|
| **Trastuzumab** (Herceptin) | 0.648 | Likely developable |
| **Adalimumab** (Humira) | 0.162 | Potential developability risk |

Trastuzumab — one of the best-behaved antibodies in clinical use — scores confidently developable. Adalimumab scores lower; this is worth reading carefully rather than as a "the model is wrong" result: adalimumab is the best-selling antibody drug in history, but its own high-concentration subcutaneous formulation (100+ mg/mL, for at-home injection) is genuinely documented in the pharmaceutical literature as requiring dedicated viscosity- and self-association-mitigation engineering — multiple patents exist specifically on managing this. A lower relative score here doesn't mean "this drug fails" (it manifestly didn't); it means adalimumab isn't in the cleanest 20% of clinical-stage antibodies by this composite measure, which lines up with real, documented formulation engineering work the drug required. This is presented as a genuinely interesting result, not overclaimed as a slam-dunk validation.

---

## Project Structure

```
antibody-developability/
├── data/                                  ← 12 assay CSVs (~400KB total, included)
│   ├── HIC.csv, ACSINS.csv, ... Tm.csv    ← raw Jain 2017 assay data
│   └── developability_merged.csv          ← merged 137×12 table + composite label
├── outputs/
│   ├── *.pkl                              ← trained models
│   ├── model_comparison.csv
│   ├── example_predictions.csv
│   └── figures/
│       └── feature_importance.png
├── src/
│   ├── sequence_features.py               ← SMILES-equivalent for proteins: sequence → features
│   ├── 01_download_data.py
│   ├── 02_load_explore.py                 ← merge + composite label construction
│   ├── 03_train_model.py
│   └── 04_predict_new_antibody.py
├── run_pipeline.sh
└── README.md
```

---

## Setup & Run

```bash
git clone https://github.com/YOUR_USERNAME/antibody-developability.git
cd antibody-developability

pip install biopython pandas scikit-learn matplotlib joblib

bash run_pipeline.sh

# Or step by step:
python3 src/01_download_data.py
python3 src/02_load_explore.py
python3 src/03_train_model.py
python3 src/04_predict_new_antibody.py
```

### Predict on your own antibody

```python
import sys
sys.path.append("src")
from importlib import import_module
predict = import_module("04_predict_new_antibody")

result = predict.predict_developability(
    heavy_seq="EVQLVESGGG...",   # your heavy chain Fv sequence
    light_seq="DIQMTQSPSS...",   # your light chain Fv sequence
    name="My antibody"
)
predict.print_result(result)
```

---

## What I Would Add With More Time

- **ESM2 protein language model embeddings** as an alternative feature set to the hand-crafted biophysical descriptors, compared head-to-head on the same train/test split — the field's current direction, but worth testing rather than assuming it helps on a dataset this small (137 antibodies may be too little data to benefit from a high-dimensional embedding).
- **Regression instead of classification** on individual assays (e.g., predict HIC retention time directly) rather than a single composite binary label — the composite label discards information; predicting the 12 raw assays separately, then combining, may generalize better.
- **A larger dataset** — combining Jain et al. (2017)'s 137 antibodies with the newer, larger Arsiwala et al. (2025) 246-antibody dataset (9 overlapping developability properties, higher-throughput assays) would roughly triple the training data.
- **Structure-aware features** (e.g., patches of surface hydrophobicity/charge from a homology model, as TAP computes) rather than sequence-only descriptors — these require a 3D structural model but are more directly tied to the physical mechanism of aggregation.

---

## CV Bullet Points

> *Built a machine learning pipeline predicting antibody developability from heavy/light chain sequences using 18 biophysical descriptors (Biopython) computed on real experimental data from Jain et al. (2017), the field's standard 137-antibody clinical-stage reference dataset.*

> *Constructed a composite developability label transparently from 12 real biophysical assays (aggregation, polyreactivity, expression, thermostability) using a z-score-based methodology consistent with published guideline thresholds (TAP); benchmarked logistic regression against random forest classifiers and validated feature importance rankings against published biophysical findings on the same dataset.*

---

## Technologies

`biopython` · `pandas` · `numpy` · `scikit-learn` · `matplotlib`

Dataset: **Jain et al. 2017** (via **Graylab/FLAb**) · 137 clinical-stage therapeutic antibodies · 12 biophysical assays
