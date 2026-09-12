"""
01_download_data.py
---------------------
Downloads the 12 Jain et al. (2017) biophysical assay CSVs from the FLAb
(Fitness Landscapes for Antibodies) repository — a curated, published
collection of real antibody developability measurements maintained by the
Gray Lab at Johns Hopkins University.

NOTE ON DATA SOURCING: the original plan called for PyTDC's `SAbDab_Chen`
dataset, which uses a developability label computed by a proprietary BIOVIA
pipeline. In this environment, TDC's own hosting (Harvard Dataverse) wasn't
reachable, so this project uses the underlying *real experimental* data the
field actually derives such labels from instead: the 12 biophysical assays
Jain et al. ran on 137 real clinical-stage/approved therapeutic antibodies.
A composite developability label is built from these assays directly in
02_load_explore.py — see that script for the full methodology.

If `pip install PyTDC` and `from tdc.single_pred import Develop` work fine
on your machine, you can use TDC's SAbDab_Chen dataset instead; the two are
different datasets measuring the same underlying concept (developability),
so results won't be directly comparable, but the pipeline code is identical.
"""

import os
import urllib.request

DATA = "data"
os.makedirs(DATA, exist_ok=True)

BASE = "https://raw.githubusercontent.com/Graylab/FLAb/main/data"

# (source path within FLAb repo, local filename, assay name, direction of
#  favorable values as annotated by FLAb's own curators: "low" = lower is
#  better/safer, "high" = higher is better/safer)
FILES = [
    ("aggregation/jain2017biophyscial_HICRT.csv",      "HIC.csv",      "HIC",      "low"),
    ("aggregation/jain2017biophysical_ACSINS.csv",      "ACSINS.csv",   "ACSINS",   "low"),
    ("aggregation/jain2017biophysical_CSIBLI.csv",      "CSIBLI.csv",   "CSIBLI",   "low"),
    ("aggregation/jain2017biophysical_SAS.csv",         "SAS.csv",      "SAS",      "low"),
    ("aggregation/jain2017biophysical_SGACSINS.csv",    "SGACSINS.csv", "SGACSINS", "high"),
    ("expression/jain2017biophysical_HEK.csv",          "HEK.csv",      "HEK",      "high"),
    ("polyreactivity/jain2017biophysical_BVPELISA.csv", "BVPELISA.csv", "BVPELISA", "low"),
    ("polyreactivity/jain2017biophysical_CICRT.csv",    "CICRT.csv",    "CICRT",    "low"),
    ("polyreactivity/jain2017biophysical_ELISA.csv",    "ELISA.csv",    "ELISA",    "low"),
    ("polyreactivity/jain2017biophysical_PSR.csv",      "PSR.csv",      "PSR",      "low"),
    ("polyreactivity/jain2017biophysical_SMACRT.csv",   "SMACRT.csv",   "SMACRT",   "low"),
    ("thermostability/jain2017biophysical_Tm.csv",      "Tm.csv",       "Tm",       "high"),
]

for src_path, local_name, assay, _direction in FILES:
    dest = os.path.join(DATA, local_name)
    if os.path.exists(dest):
        print(f"✓ {local_name} already present, skipping")
        continue
    print(f"Downloading {assay} assay data...")
    urllib.request.urlretrieve(f"{BASE}/{src_path}", dest)
    print(f"  ✓ saved to {dest}")

print("\n✓ All 12 assay files ready. Proceed to 02_load_explore.py")
