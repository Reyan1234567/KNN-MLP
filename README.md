# Heart Failure Prediction (`heart.csv`) — From-Scratch KNN & MLP-1

Clean, plain-Python supervised learning study on `heart.csv` (918 patients, 12 columns) using **only** `numpy`, `pandas`, and `matplotlib` (no `scikit-learn`, `scipy`, `torch`, or `tensorflow`).

## Directory Layout

```text
.
├── data/
│   └── heart.csv         # Raw dataset (918 rows, 12 columns)
├── src/
│   ├── pipeline.py       # Stratified splits, leak-free preprocessing, and metrics
│   └── models.py         # Shared KNN (distances, predict) and MLP-1 (activations, losses, grads, training)
├── notebooks/
│   ├── knn.ipynb         # EDA, KNN 5-fold CV sweep, threshold sweep, and ablations
│   ├── mlp.ipynb         # 8 activation/loss pairings, LR, epoch & threshold sweeps, ablations
│   └── evaluation.ipynb  # Final holdout test_df evaluation, weights, error analysis, seed=123 check
├── pyproject.toml
└── README.md
```

## Reproducibility

To reproduce the final held-out evaluation (`test_df` scores, confusion matrices, feature weights, error analysis, and `SEED = 123` check), open `notebooks/evaluation.ipynb` in Jupyter / VS Code and click **Run All**.  
To also re-run the 5-fold CV sweeps, plots, and ablations from scratch, run `notebooks/knn.ipynb` and `notebooks/mlp.ipynb` the same way.

* **Primary Seed:** `SEED = 42` (used for 80/20 split, 5-fold CV, weight initialization, and Perceptron shuffling)
* **Robustness Check Seed:** `SEED = 123` (evaluates locked configurations end-to-end without retuning)

## Pipeline & Locked Configurations

1. **Leak-free preprocessing (`src/pipeline.py`):** Stratified 80/20 split (`734` dev / `184` test) first, then stratified 5-fold CV inside `train_full_df`. Sentinel `0 -> NaN` median imputation (`RestingBP`, `Cholesterol`), full one-hot encoding (`drop_first=False`, including `FastingBS`), and `NUM_COLS` scaling (`zscore` / `minmax` / `none`) are fitted strictly on each training fold.
2. **Locked KNN (`notebooks/knn.ipynb`):** `manhattan` ($L_1$) distance, `K = 15`, Z-score + median imputation, `threshold = 0.50` baseline (plus `5/15` clinical screening, max CV `F2` with `Precision >= 0.80`), with deterministic smaller-mean-distance tie-breaking.
3. **Locked MLP-1 (`notebooks/mlp.ipynb`):** `sigmoid` activation + Binary Cross-Entropy (`sigmoid_bce`), `lr = 0.05`, `epochs = 500`, `threshold = 0.50` baseline (plus `0.30` clinical screening, max CV `F2` with `Precision >= 0.80`).
