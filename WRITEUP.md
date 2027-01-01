# NFL Big Data Bowl 2027 — Combine to career

Repository: https://github.com/alexsysctrl/nfl-big-data-bowl
Commit: `see latest commit on main`

## Headline result

Forward-chained 2023 → 2024 calibration → 2025 test: a calibration-selected **60% XGBoost / 40% train-mean blend** reached **MAE 192.72 versus 271.69 for the mean-only predictor**, with **Pearson r = 0.746**. The tracking-aware three-way blend (25% base / 40% all-tracking / 35% mean) reached **207.74**, so tracking features help but do not beat the simpler blend on this holdout. The earlier 55% / 45% blend at 199.49 is superseded.

## Data and method

The dataset has **510 rookie prospects** with Combine measurements, draft context, and career outcomes. I merged `combine_results.csv`, `players.csv`, and `player_career_successes.csv` on `nfl_id`. The target is total career offensive + defensive + special-teams snaps, log-transformed to reduce skew. Numeric features are median-imputed and scaled; position, conference, and other categorical fields are one-hot encoded with unknown categories ignored.

Validation is forward-chained: train on 2023, calibrate on 2024, test on 2025. I compared a train-mean predictor, ridge regression, a random forest, and XGBoost with an absolute-error objective. I also tested a forward 2023 → 2024 calibration → 2025 test. The repository contains the scripts, predictions, feature importances, blend metrics, and figures needed to reproduce the analysis.

## Measured results

| Model | MAE in snaps | Pearson r |
|---|---:|---:|
| Train-mean log predictor | 271.69 | ~0 |
| Ridge on log snaps | 342.05 | 0.416 |
| Random forest on log snaps | 310.44 | 0.739 |
| XGBoost absolute error | 390.63 | 0.742 |
| **60% XGBoost / 40% mean blend, forward-chained** | **192.72** | **0.746** |
| 25% base / 40% all-tracking / 35% mean blend | 207.74 | — |
| XGBoost only, with career-years feature | 295.77 | 0.733 |
| Forward calibration only | 303.33 | 0.313 |

The reproducible forward-chained runs are `nfl_forward_blend.py`, `nfl_three_way_blend_all.py`, and `nfl_tracking_feature_audit.py`; they print calibration-selected weights and the single test evaluation. The earlier `nfl_analysis.png` is retained only as the random-holdout diagnostic and is not the headline result.

## What the model actually learns

Draft position and draft overall pick carry most of the signal. That is useful context, but it is not the whole story: Combine height, athleticism score, hand size, arm length, wing span, forty time, vertical, broad jump, and other measurements add smaller but real signal. A position-specific model is the next logical step because a forty time or hand size has different meaning for a defender and a receiver.

The earlier forward calibration reduced MAE from **563.71 to 303.33**, but Pearson was only **0.313**. The career-years model above is the stronger base; its calibration and test metrics are printed by the script rather than taken from the old figure.

## Limits and next improvements

This is **510 rows and one holdout year**, not a large independent test set. Career snaps are skewed, and log transformation changes the error metric. The blend weights were selected on the 2024 calibration split, so these MAE values are still optimistic; the independent audit recomputed the 60/40 artifact to within **2.3e-13**. The tracking audit found weak but real acceleration and speed signal; the all-tracking arm did not beat the simpler blend.

Next I would use per-drill speed and agility features and evaluate on a genuinely untouched later draft class. The win condition is lower MAE without losing the correlation, not just a lower number on one split.
