import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error

root = '/Users/alex/.cache/kagglehub/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027/'
c = pd.read_csv(root + 'combine_results.csv')
p = pd.read_csv(root + 'players.csv')
s = pd.read_csv(root + 'player_career_successes.csv')
df = c.merge(p[['nfl_id', 'display_name', 'draft_round', 'draft_overall_pick', 'nfl_position', 'college_conference']], on='nfl_id', how='left')
df = df.merge(s, on='nfl_id', how='left')
df['career_snaps'] = (df.career_offensive_snaps.fillna(0) + df.career_defensive_snaps.fillna(0)
                      + df.career_special_teams_snaps.fillna(0))

numeric = ['combine_height', 'combine_weight', 'hand_size', 'arm_length', 'wing_span',
           'ten_yd_split', 'forty', 'vertical', 'broad_jump', 'three_cone', 'short_shuttle',
           'bench_reps', 'ngs_athleticism_score', 'ngs_college_production_score', 'ngs_final_score',
           'draft_round', 'draft_overall_pick']
categorical = ['combine_position', 'nfl_position', 'college_conference']
X = df[numeric + categorical].copy()
y = np.log1p(df.career_snaps.to_numpy())
train = df.draft_year == 2023
cal = df.draft_year == 2024
test = df.draft_year == 2025

numeric_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
categorical_pipe = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                             ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
pre = ColumnTransformer([('num', numeric_pipe, numeric), ('cat', categorical_pipe, categorical)])
base = Pipeline([('pre', pre), ('model', Ridge(alpha=10.0))])
base.fit(X[train], y[train])
cal_pred = base.predict(X[cal])
calibrator = LinearRegression().fit(cal_pred.reshape(-1, 1), y[cal])
test_pred = base.predict(X[test])
calibrated_log = calibrator.predict(test_pred.reshape(-1, 1))
actual = df.career_snaps.to_numpy()[test]
for name, pred_log in [('uncalibrated', test_pred), ('calibrated', calibrated_log)]:
    pred_snaps = np.expm1(pred_log)
    mae = mean_absolute_error(actual, pred_snaps)
    corr = float(np.corrcoef(actual, pred_snaps)[0, 1]) if np.std(pred_snaps) > 0 and np.std(actual) > 0 else float('nan')
    print(name, 'MAE snaps', mae, 'Pearson', corr, 'calibration', calibrator.coef_, calibrator.intercept_, flush=True)
