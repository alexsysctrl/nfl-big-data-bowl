# NFL Big Data Bowl 2027 — Combine to career

Reproduces the 510-prospect Combine-to-career baseline and the forward-chained 2025 holdout.

## Files

- `nfl_tracking_feature_audit.py`: calibration-only comparison of physical tracking and all-tracking feature arms.
- `nfl_three_way_blend_all.py`: selects base/all-tracking/mean weights on calibration, then evaluates test once.
- `nfl_forward_blend.py`: two-way calibration-selected mean blend.
- `combine_tracking_features.csv` and `extract_combine_tracking.py`: tracking summaries used by the audit.
- Validation JSON and prediction CSVs: measured weights and outputs.

## Reproduce

Set `NFL_COMPE_DATA` to the directory containing `combine_results.csv`, `players.csv`, and `player_career_successes.csv`; set `NFL_OUT_DIR` to the directory containing the saved prediction and validation files.

```bash
uv run --with pandas --with numpy --with scikit-learn --with xgboost python nfl_tracking_feature_audit.py
uv run --with pandas --with numpy --with scikit-learn python nfl_three_way_blend_all.py
```

## Measured result

On the 2025 holdout, the mean log predictor had MAE **271.69 snaps**. A calibration-selected **60% XGBoost / 40% train-mean blend** reached **192.72**, with Pearson **0.746**. The tracking-aware three-way blend reached **207.74**, so the tracking features help but do not beat the simpler blend on this holdout. The earlier 55% / 45% blend at 199.49 is superseded.
