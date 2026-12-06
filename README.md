# Well-Log Lithofacies Classification (Oil & Gas Subsurface ML)

End-to-end petrophysical quality control, geological feature engineering, and blind-well machine learning to classify subsurface rock lithofacies from wireline well logs in the **Hugoton and Panoma Gas Fields (Kansas, USA)**.

> **Built & validated in Kaggle**, then structured into a clean, reproducible Python repository.

---

## Project Highlights & Real-World Engineering Decisions

1. **Leakage-Free Blind-Well Validation (`LeaveOneGroupOut`):**
   * Random row splitting on depth-indexed well logs creates severe spatial autocorrelation leakage (**`0.706` fake accuracy / `0.686` Macro-F1** vs. **`0.506` real blind-well accuracy / `0.396` Macro-F1**).
   * All model comparisons evaluate strictly on **unseen wells** (`9` genuine wells, `4,066` depth samples).
2. **Petrophysical Audit & Quality Control:**
   * Removed `3` exact same-well `(Well Name, Depth)` duplicates (`4,149 -> 4,146` rows).
   * Detected `148` cross-well duplicate rows caused by the composite pseudo-well `Recruit F9` sharing rows with genuine wells (`CHURCHMAN BIBLE`, `SHRIMPLIN`) and excluded `Recruit F9` from blind-well evaluation folds.
   * Flagged `23` borehole washout rows (`PHIND > 45%` or `PE < 1.2 b/e`) with `BadHole_Flag` and winsorized extreme washout spikes while preserving real high-GR marker beds (`GR > 200 API` in `B5 LM` / `C LM`).
   * Benchmarked blind-well Random Forest `PE` imputation (`MAE = 0.640 b/e`, `R² = 0.152` on `SHRIMPLIN`) against native `NaN` handling in XGBoost—proving native `NaN` handling outperforms noisy imputation.
3. **Geological Feature Engineering & Post-Processing:**
   * Added `log1p(GR)`, within-well z-scores (`GR_log_well_z`, `ILD_log10_well_z`, `PHIND_clean_well_z`), vertical bed-boundary gradients, and centered rolling windows (`5` and `11` depth samples).
   * Applied square-root balanced sample weights (`sqrt(balanced)`) and centered **depth probability smoothing (`window=5`)** to remove thin-bed flickering.
4. **Rock-Physics Explainability (SHAP):**
   * Verified with `shap.TreeExplainer` that `PS` (Packstone-Grainstone Limestone) predictions are driven by marine environment (`NM_M`), high `PE`, low well-normalized `GR`, and high `ILD_log10`.

---

## Blind-Well Results (`LeaveOneGroupOut` across 9 Real Wells)

| Experiment | Exact Accuracy | Adjacent Facies Accuracy | Weighted F1 | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Random Row Split *(Leakage Trap)* | 0.706 | — | — | 0.686 |
| Raw 7 Curves Baseline (`XGBoost`, `lr=0.05`) | 0.512 | — | 0.493 | 0.396 |
| + Geological Features & Native `NaN` `PE` | 0.537 | 0.913 | 0.520 | 0.423 |
| + Geological Features & Imputed `PE` | 0.535 | — | 0.515 | 0.417 |
| + Sqrt Class Weights (`XGBoost`) | 0.531 | 0.912 | 0.518 | 0.428 |
| **Final: XGBoost + Sqrt Weights + Depth Smoothing (`win=5`)** | **0.538** | **0.909** | **0.521** | **0.430** |

*Physical note from error analysis:* Rare phylloid-algal bafflestone (`BS`) overlaps strongly with packstone-grainstone (`PS`) on standard wireline curves because both are clean marine limestones primarily separated by core fossil fabric rather than bulk log responses.

---

## Repository Structure

```text
well-log-lithology/
├── data/
│   ├── raw/                 # Raw dataset (see data/README.md)
│   ├── processed/           # Cleaned & feature-engineered tables
│   └── README.md            # Curves, geological facies definitions & source
├── notebooks/               # Kaggle notebook (.ipynb)
├── outputs/
│   ├── figures/             # Well-log displays, confusion matrices & SHAP plots
│   └── models/              # Saved XGBoost model, feature list & blind predictions
├── src/
│   ├── data_loader.py       # Download/load dataset & map facies labels
│   ├── preprocessing.py     # Deduplication, washout QC & real-well filtering
│   ├── features.py          # Petrophysical transforms, z-scores & rolling context
│   ├── train_evaluate.py    # Leave-One-Well-Out CV, smoothing & model export
│   └── run_pipeline.py      # End-to-end CLI runner
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/<your-username>/well-log-lithology.git
cd well-log-lithology
pip install -r requirements.txt
```

### 2. Run Locally (End-to-End Pipeline)
```bash
python -m src.run_pipeline
```
This downloads `facies_vectors.csv` (if not already in `data/raw/`), runs QC & feature engineering, evaluates blind-well `LeaveOneGroupOut` CV, and saves the final model + `blind_well_predictions.csv` into `outputs/models/`.

### 3. Run in Kaggle
1. Upload or import the notebook in `notebooks/` to Kaggle.
2. Enable **Internet ON** in Kaggle Notebook Options (or attach `facies_vectors.csv` as an Input dataset).
3. Click **Run All**.

---

## Dataset & Attribution
* **Source:** SEG 2016 Machine Learning Contest / University of Kansas Hugoton & Panoma Gas Field dataset (`https://github.com/seg/2016-ml-contest`).
* See [`data/README.md`](data/README.md) for full curve units and the 9 lithofacies classes.
