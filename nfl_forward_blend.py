#!/usr/local/bin/python3
"""Select the forward-chained mean blend on calibration, then measure test."""
from pathlib import Path
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

ROOT = Path(os.environ.get('NFL_OUT_DIR', '.'))
means = json.loads((ROOT / 'nfl_forward_means.json').read_text())
mean_calibration = float(np.expm1(means['calibration_log_mean']))
mean_test = float(np.expm1(means['test_log_mean']))
report = {'mean_calibration_prediction': mean_calibration,
          'mean_test_prediction': mean_test, 'arms': {}}
for arm in ['base', 'tracking']:
    cal = pd.read_csv(ROOT / f'nfl_{arm}_calibration_predictions.csv')
    test = pd.read_csv(ROOT / f'nfl_{arm}_test_predictions.csv')
    assert cal['nfl_id'].is_unique and test['nfl_id'].is_unique
    actual_cal = cal['actual_snaps'].to_numpy(dtype=float)
    pred_cal = cal['pred_snaps'].to_numpy(dtype=float)
    actual_test = test['actual_snaps'].to_numpy(dtype=float)
    unblended_test_mae = mean_absolute_error(actual_test, test['pred_snaps'].to_numpy(dtype=float))
    mean_test_mae = mean_absolute_error(actual_test, np.full(len(test), mean_test))
    best = None
    for w in np.arange(0.0, 1.0001, 0.01):
        blended = w * pred_cal + (1 - w) * mean_calibration
        mae = mean_absolute_error(actual_cal, blended)
        if best is None or mae < best[0]:
            best = (float(mae), float(w))
    cal_mae, weight = best
    pred_test = weight * test['pred_snaps'].to_numpy(dtype=float) + (1 - weight) * mean_test
    blended_test_mae = mean_absolute_error(actual_test, pred_test)
    out = test[['nfl_id']].copy()
    out['pred_snaps'] = pred_test
    out.to_csv(ROOT / f'nfl_{arm}_forward_blend_test_predictions.csv', index=False)
    report['arms'][arm] = {
        'calibration_rows': len(cal), 'test_rows': len(test),
        'selected_weight': weight, 'calibration_mae': cal_mae,
        'test_prediction_rows': len(out),
        'test_ids_unique': bool(test['nfl_id'].is_unique),
        'unblended_test_mae': unblended_test_mae,
        'mean_test_mae': mean_test_mae,
        'blended_test_mae': blended_test_mae,
    }
    print(arm, json.dumps(report['arms'][arm]), flush=True)
(ROOT / 'nfl-forward-blend-validation.json').write_text(json.dumps(report, indent=2) + '\n')
