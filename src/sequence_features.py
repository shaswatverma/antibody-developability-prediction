"""
sequence_features.py
----------------------
Shared featurization module used by both the training script and the final
prediction tool. Converts an antibody's heavy + light chain amino acid
sequences into numeric biophysical features a model can learn from.

Every feature here is computed independently for the heavy chain and the
light chain (prefixed accordingly), since developability liabilities can
originate from either chain individually or from their combination.
"""

import re

import pandas as pd
from Bio.SeqUtils.ProtParam import ProteinAnalysis


def count_glycosylation_motifs(seq):
    """N-X-S/T motif (X != Proline) — the sequence signature recognized by
    the cell's glycosylation machinery. An unintended N-glycosylation site
    in the wrong spot is a known, well-documented antibody liability: it
    can alter folding, stability, or trigger unwanted immune recognition.
    """
    return len(re.findall(r"N[^P][ST]", seq))


def compute_chain_features(seq, prefix):
    """Standard biophysical descriptors for one antibody chain."""
    seq = seq.upper().replace("*", "")
    analysis = ProteinAnalysis(seq)
    return {
        f"{prefix}_length": len(seq),
        f"{prefix}_aromaticity": analysis.aromaticity(),
        f"{prefix}_instability_index": analysis.instability_index(),
        f"{prefix}_isoelectric_point": analysis.isoelectric_point(),
        f"{prefix}_gravy": analysis.gravy(),                      # hydrophobicity
        f"{prefix}_charge_at_ph7": analysis.charge_at_pH(7.0),
        f"{prefix}_n_glyco_motifs": count_glycosylation_motifs(seq),
        f"{prefix}_free_cysteines": seq.count("C"),
    }


def featurize_antibody(heavy_seq, light_seq):
    """Combine heavy-chain and light-chain features into one feature dict
    for a single antibody, plus two features that specifically capture
    heavy/light *interplay* (total size, and charge imbalance between the
    two chains — the same "Fv charge symmetry" concept TAP's own guidelines
    flag as a developability risk factor)."""
    heavy_feats = compute_chain_features(heavy_seq, "heavy")
    light_feats = compute_chain_features(light_seq, "light")
    combined = {**heavy_feats, **light_feats}
    combined["total_length"] = combined["heavy_length"] + combined["light_length"]
    combined["charge_asymmetry"] = abs(combined["heavy_charge_at_ph7"] - combined["light_charge_at_ph7"])
    return combined


def featurize_dataframe(df, heavy_col="heavy", light_col="light"):
    """Featurize every antibody in a dataframe."""
    rows = [featurize_antibody(h, l) for h, l in zip(df[heavy_col], df[light_col])]
    return pd.DataFrame(rows)
