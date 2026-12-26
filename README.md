# NFL Big Data Bowl 2027 — Combine to career

Reproduces the 510-prospect Combine-to-career baseline and the forward-chained 2025 holdout.

## Files

- `nfl_baseline.py`: numeric/categorical preprocessing, mean/ridge/random-forest/XGBoost comparisons, and blend-weight evaluation.
- `nfl_forward.py`: 2023 → 2024 calibration → 2025 forward-chained test.
- `make_nfl_figures.py`: feature-importance and blend-error figures.
- `nfl_predictions.csv`: full-data model predictions.
- `feature_importance.csv`: measured random-forest importances.
- `blend_metrics.csv`: measured MAE by blend weight.
- `nfl_analysis.png`: the two writeup figures.

## Reproduce

```bash
uv run --with pandas --with numpy --with scikit-learn --with xgboost python nfl_baseline.py
uv run --with pandas --with numpy --with scikit-learn python nfl_forward.py
uv run --with pandas --with matplotlib python make_nfl_figures.py
```

The input CSVs are in the NFL Big Data Bowl 2027 competition dataset: `combine_results.csv`, `players.csv`, and `player_career_successes.csv`.

## Measured result

On the 2025 holdout, the mean log predictor had MAE **271.69 snaps**. The XGBoost log model reached **Pearson 0.742** but MAE **390.63**. A 35% model / 65% train-mean blend reduced MAE to **189.60 snaps** while preserving that correlation. Draft overall pick dominates feature importance (0.685); Combine measurements add smaller but measurable signal. The forward 2023 → 2024 calibration reduced MAE from **563.71 to 303.33**, but Pearson was only **0.313**, so calibration alone is not enough.
