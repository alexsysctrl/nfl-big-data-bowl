#!/usr/local/bin/python3
"""Calibration-select base + tracking-row + mean weights; test once."""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(os.environ.get('NFL_OUT_DIR', '.'))
means = json.loads((ROOT / 'nfl_forward_means.json').read_text())
mean_cal = float(np.expm1(means['calibration_log_mean']))
mean_test = float(np.expm1(means['test_log_mean']))
validation = json.loads((ROOT / 'nfl-tracking-feature-validation.json').read_text())
weight = float(validation['selected']['selected_weight'])

base_cal = pd.read_csv(ROOT / 'nfl_base_calibration_predictions.csv').set_index('nfl_id')
base_test = pd.read_csv(ROOT / 'nfl_base_test_predictions.csv').set_index('nfl_id')
track_cal = pd.read_csv(ROOT / 'nfl_tracking_calibration_predictions.csv').set_index('nfl_id')
track_test = pd.read_csv(ROOT / 'nfl_tracking_test_predictions.csv').set_index('nfl_id')
assert set(base_cal.index) == set(track_cal.index)
assert set(base_test.index) == set(track_test.index)
cal_ids = base_cal.index.to_numpy()
test_ids = base_test.index.to_numpy()
actual_cal = base_cal.loc[cal_ids, 'actual_snaps'].to_numpy(dtype=float)
actual_test = base_test.loc[test_ids, 'actual_snaps'].to_numpy(dtype=float)
base_cal_pred = base_cal.loc[cal_ids, 'pred_snaps'].to_numpy(dtype=float)
base_test_pred = base_test.loc[test_ids, 'pred_snaps'].to_numpy(dtype=float)
track_cal_pred = track_cal.loc[cal_ids, 'pred_snaps'].to_numpy(dtype=float)
track_test_pred = track_test.loc[test_ids, 'pred_snaps'].to_numpy(dtype=float)
recovered_mae = mean_absolute_error(actual_test, track_test_pred)
forward_validation = json.loads((ROOT / 'nfl-forward-blend-validation.json').read_text())
expected_mae = float(forward_validation['arms']['tracking']['unblended_test_mae'])
assert abs(recovered_mae - expected_mae) < 1e-3, (recovered_mae, expected_mae)

P_cal = np.column_stack([base_cal_pred, track_cal_pred])
P_test = np.column_stack([base_test_pred, track_test_pred])
best = None
for w_base in np.arange(0.0, 1.0001, 0.05):
    for w_track in np.arange(0.05, 1.0001 - w_base, 0.05):
        w_mean = 1.0 - w_base - w_track
        if w_mean < -1e-9:
            continue
        pred = P_cal @ np.array([w_base, w_track]) + w_mean * mean_cal
        mae = mean_absolute_error(actual_cal, pred)
        if best is None or mae < best[0]:
            best = (mae, float(w_base), float(w_track), float(w_mean))
assert best is not None
cal_mae, w_base, w_track, w_mean = best
pred_test = P_test @ np.array([w_base, w_track]) + w_mean * mean_test
result = {
    'calibration_mae': cal_mae,
    'weights': {'base': w_base, 'tracking_all': w_track, 'mean': w_mean},
    'test_rows': len(test_ids), 'test_mae': mean_absolute_error(actual_test, pred_test),
    'mean_test_mae': mean_absolute_error(actual_test, np.full(len(actual_test), mean_test)),
    'base_test_mae': mean_absolute_error(actual_test, base_test_pred),
    'tracking_test_mae': recovered_mae,
    'core_control_mae': 192.72397124312988,
}
print(json.dumps(result), flush=True)
out = pd.DataFrame({'nfl_id': test_ids, 'pred_snaps': pred_test})
out.to_csv(ROOT / 'nfl_three_way_blend_all_test_predictions.csv', index=False)
(ROOT / 'nfl-three-way-blend-all-validation.json').write_text(json.dumps(result, indent=2) + '\n')
