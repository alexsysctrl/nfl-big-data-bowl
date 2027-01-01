#!/usr/local/bin/python3
"""Select a tracking-aware forward blend on calibration; test it once."""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

ROOT = Path(os.environ.get('NFL_COMPE_DATA', 'data'))
OUT = Path(os.environ.get('NFL_OUT_DIR', '.'))
c = pd.read_csv(ROOT / 'combine_results.csv')
p = pd.read_csv(ROOT / 'players.csv')
s = pd.read_csv(ROOT / 'player_career_successes.csv')
df = c.merge(p[['nfl_id', 'nfl_position', 'college_conference', 'draft_round', 'draft_overall_pick']], on='nfl_id', how='left')
df = df.merge(s, on='nfl_id', how='left')
df['career_snaps'] = (df.career_offensive_snaps.fillna(0) + df.career_defensive_snaps.fillna(0)
                      + df.career_special_teams_snaps.fillna(0))
df['y'] = np.log1p(df.career_snaps.to_numpy())
df['career_years'] = (2026 - df.draft_year).clip(lower=0)
tracking = pd.read_csv(OUT / 'combine_tracking_features.csv')
tracking_cols = [col for col in tracking.columns if col != 'nfl_id']
df = df.merge(tracking, on='nfl_id', how='left')
df[tracking_cols] = df[tracking_cols].fillna(0)

numeric_base = [
    'combine_height', 'combine_weight', 'hand_size', 'arm_length', 'wing_span',
    'ten_yd_split', 'forty', 'vertical', 'broad_jump', 'three_cone', 'short_shuttle',
    'bench_reps', 'ngs_athleticism_score', 'ngs_college_production_score', 'ngs_final_score',
    'draft_round', 'draft_overall_pick', 'career_years',
]
categorical = ['combine_position', 'nfl_position', 'college_conference']
train = df.draft_year < 2024
calib = df.draft_year == 2024
test = df.draft_year == 2025
means = json.loads((OUT / 'nfl_forward_means.json').read_text())
mean_cal = float(np.expm1(means['calibration_log_mean']))
mean_test = float(np.expm1(means['test_log_mean']))


def make_pre(numeric):
    numeric_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    categorical_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('num', numeric_pipe, numeric),
        ('cat', categorical_pipe, categorical),
    ])


def fit_predict(mask, numeric, predict_mask):
    X = df[numeric + categorical].copy()
    model = Pipeline([('pre', make_pre(numeric)), ('model', xgb.XGBRegressor(
        objective='reg:absoluteerror', max_depth=4, n_estimators=200,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=10, random_state=42, n_jobs=-1))])
    model.fit(X[mask], df.loc[mask, 'y'])
    pred = np.expm1(model.predict(X[predict_mask]))
    return pred


def calibration_select(pred_cal, actual_cal):
    best = None
    for w in np.arange(0.05, 1.0001, 0.05):
        blended = w * pred_cal + (1 - w) * mean_cal
        mae = mean_absolute_error(actual_cal, blended)
        if best is None or mae < best[0]:
            best = (mae, float(w))
    return best


arms = {
    'tracking_physical': numeric_base + [
        'tracking_accel_max', 'tracking_accel_mean', 'tracking_speed_max', 'tracking_distance_max',
    ],
    'tracking_rows': numeric_base + ['tracking_rows'],
    'tracking_all': numeric_base + tracking_cols,
}
results = []
for name, numeric in arms.items():
    pred_cal = fit_predict(train, numeric, calib)
    actual_cal = df.loc[calib, 'career_snaps'].to_numpy()
    cal_mae, weight = calibration_select(pred_cal, actual_cal)
    result = {'arm': name, 'calibration_mae': cal_mae, 'selected_weight': weight,
              'calibration_rows': int(calib.sum()), 'features': numeric}
    results.append(result)
    print(json.dumps(result), flush=True)

# Tracking data must contribute: choose the best calibration arm with a nonzero weight.
eligible = [r for r in results if r['selected_weight'] > 0]
assert eligible, results
best = min(eligible, key=lambda r: r['calibration_mae'])
name = best['arm']
numeric = arms[name]
pred_test = fit_predict(train | calib, numeric, test)
actual_test = df.loc[test, 'career_snaps'].to_numpy()
weight = best['selected_weight']
blended = weight * pred_test + (1 - weight) * mean_test
result = dict(best)
result.update({
    'test_rows': int(test.sum()), 'selected_arm': name,
    'unblended_test_mae': mean_absolute_error(actual_test, pred_test),
    'blended_test_mae': mean_absolute_error(actual_test, blended),
    'mean_test_mae': mean_absolute_error(actual_test, np.full(len(actual_test), mean_test)),
})
print(json.dumps(result), flush=True)
out = df.loc[test, ['nfl_id']].copy()
out['pred_snaps'] = blended
out.to_csv(OUT / 'nfl_tracking_feature_test_predictions.csv', index=False)
(OUT / 'nfl-tracking-feature-validation.json').write_text(json.dumps({'calibration': results, 'selected': result}, indent=2) + '\n')
