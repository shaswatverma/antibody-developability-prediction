#!/usr/bin/env bash
# run_pipeline.sh — Run the full antibody developability pipeline end to end.
# Usage: bash run_pipeline.sh

set -e  # exit on first error

echo "=================================================="
echo "  Antibody Developability Prediction Pipeline"
echo "=================================================="
echo ""

if [ ! -f "data/HIC.csv" ]; then
    echo "[0/4] Data not found — downloading..."
    python3 src/01_download_data.py
    echo ""
fi

echo "[1/4] Merging assays and building composite developability label..."
python3 src/02_load_explore.py

echo ""
echo "[2/4] Training and evaluating classifiers..."
python3 src/03_train_model.py

echo ""
echo "[3/4] Predicting on known therapeutic antibodies (sanity check)..."
python3 src/04_predict_new_antibody.py

echo ""
echo "=================================================="
echo "  Pipeline complete!"
echo "=================================================="
echo ""
echo "Outputs:"
echo "  Merged dataset   →  data/developability_merged.csv"
echo "  Trained models   →  outputs/*.pkl"
echo "  Predictions      →  outputs/example_predictions.csv"
echo "  Figures          →  outputs/figures/"
echo ""
