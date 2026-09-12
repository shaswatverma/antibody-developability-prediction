"""
04_predict_new_antibody.py
-----------------------------
Step 4 — Predict developability for a new antibody from its heavy + light
chain sequences alone.

Sanity-checked on trastuzumab (Herceptin) and adalimumab (Humira) —
real, approved, commercially successful therapeutic antibodies. Both are
public knowledge; sequences below are the published variable-region
sequences (Fv), sourced from IMGT/INN records.
"""

import sys
import os
import joblib
import pandas as pd

sys.path.append("src")
from sequence_features import featurize_antibody

OUT = "outputs"


def predict_developability(heavy_seq, light_seq, name=None):
    model = joblib.load(f"{OUT}/developability_model.pkl")
    features = pd.DataFrame([featurize_antibody(heavy_seq, light_seq)])
    prob = model.predict_proba(features)[0][1]
    return {
        "name": name or "unnamed",
        "developability_probability": round(float(prob), 3),
        "flag": "Likely developable" if prob >= 0.5 else "Potential developability risk",
    }


def print_result(result):
    print(f"\n{'=' * 50}")
    print(f"Antibody: {result['name']}")
    print(f"{'=' * 50}")
    print(f"  Developability probability: {result['developability_probability']}")
    print(f"  Assessment: {result['flag']}")


if __name__ == "__main__":
    # Real, published therapeutic antibody Fv sequences (variable regions)
    antibodies = {
        "Trastuzumab (Herceptin) — approved breast cancer antibody": (
            "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS",
            "DIQMTQSPSSLSASVGDRVTITCRASQDVNTAVAWYQQKPGKAPKLLIYSASFLYSGVPSRFSGSRSGTDFTLTISSLQPEDFATYYCQQHYTTPPTFGQGTKVEIK",
        ),
        "Adalimumab (Humira) — approved autoimmune-disease antibody": (
            "EVQLVESGGGLVQPGRSLRLSCAASGFTFDDYAMHWVRQAPGKGLEWVSAITWNSGHIDYADSVEGRFTISRDNAKNSLYLQMNSLRAEDTAVYYCAKVSYLSTASSLDYWGQGTLVTVSS",
            "DIQMTQSPSSLSASVGDRVTITCRASQGIRNYLAWYQQKPGKAPKLLIYAASTLQSGVPSRFSGSGSGTDFTLTISSLQPEDVATYYCQRYNRAPYTFGQGTKVEIK",
        ),
    }

    results = []
    for name, (heavy, light) in antibodies.items():
        result = predict_developability(heavy, light, name=name)
        print_result(result)
        results.append(result)

    pd.DataFrame(results).to_csv(f"{OUT}/example_predictions.csv", index=False)
    print(f"\n✓ Example predictions saved to {OUT}/example_predictions.csv")
