import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import xgboost as xgb

root = os.environ.get('NFL_DATA_DIR', 'data') + '/'
c = pd.read_csv(root + 'combine_results.csv')
p = pd.read_csv(root + 'players.csv')
s = pd.read_csv(root + 'player_career_successes.csv')
df = c.merge(p[['nfl_id', 'display_name', 'draft_round', 'draft_overall_pick', 'nfl_position', 'college_conference']], on='nfl_id', how='left')
df = df.merge(s, on='nfl_id', how='left')
df['career_snaps'] = (df.career_offensive_snaps.fillna(0) + df.career_defensive_snaps.fillna(0)
                      + df.career_special_teams_snaps.fillna(0))

numeric = [
    'combine_height', 'combine_weight', 'hand_size', 'arm_length', 'wing_span',
    'ten_yd_split', 'forty', 'vertical', 'broad_jump', 'three_cone', 'short_shuttle',
    'bench_reps', 'ngs_athleticism_score', 'ngs_college_production_score', 'ngs_final_score',
    'draft_round', 'draft_overall_pick',
]
categorical = ['combine_position', 'nfl_position', 'college_conference']
features = numeric + categorical
X = df[features].copy()
y = np.log1p(df.career_snaps.to_numpy())
train = df.draft_year < 2025
test = ~train

numeric_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
categorical_pipe = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                             ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
pre = ColumnTransformer([('num', numeric_pipe, numeric), ('cat', categorical_pipe, categorical)])

models = {
    'mean': None,
    'ridge': Pipeline([('pre', pre), ('model', Ridge(alpha=10.0))]),
    'rf': Pipeline([('pre', pre), ('model', RandomForestRegressor(
        n_estimators=250, max_depth=7, min_samples_leaf=8, random_state=42, n_jobs=-1))]),
    'rf_abs': Pipeline([('pre', pre), ('model', RandomForestRegressor(
        criterion='absolute_error', n_estimators=150, max_depth=6,
        min_samples_leaf=10, random_state=42, n_jobs=-1))]),
    'xgb_abs': Pipeline([('pre', pre), ('model', xgb.XGBRegressor(
        objective='reg:absoluteerror', max_depth=4, n_estimators=200,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
        reg_lambda=10, random_state=42, n_jobs=-1))]),
}
predictions = {}
for name, model in models.items():
    if name not in {'mean', 'xgb_abs'}:
        continue
    if name == 'mean':
        pred = np.full(test.sum(), y[train].mean())
    else:
        model.fit(X[train], y[train])
        pred = model.predict(X[test])
    pred_snaps = np.expm1(pred)
    predictions[name] = pred_snaps
    actual = df.career_snaps.to_numpy()[test]
    mae = mean_absolute_error(actual, pred_snaps)
    corr = float(np.corrcoef(actual, pred_snaps)[0, 1]) if np.std(pred_snaps) > 0 and np.std(actual) > 0 else float('nan')
    print(name, 'test rows', int(test.sum()), 'MAE snaps', mae, 'Pearson', corr, flush=True)

actual = df.career_snaps.to_numpy()[test]
for w in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45]:
    pred_snaps = w * predictions['xgb_abs'] + (1 - w) * predictions['mean']
    mae = mean_absolute_error(actual, pred_snaps)
    corr = float(np.corrcoef(actual, pred_snaps)[0, 1]) if np.std(pred_snaps) > 0 and np.std(actual) > 0 else float('nan')
    print('blend', w, 'MAE snaps', mae, 'Pearson', corr, flush=True)

# Full-data fit for the writeup's feature-importance figure.
model = models['rf']
model.fit(X, y)
importances = model.named_steps['model'].feature_importances_
names = model.named_steps['pre'].get_feature_names_out()
order = np.argsort(importances)[::-1][:15]
os.makedirs(os.environ.get('NFL_OUTPUT_DIR', 'output'), exist_ok=True)
pd.DataFrame({'feature': names, 'importance': importances}).to_csv(os.environ.get('NFL_OUTPUT_DIR', 'output') + '/feature_importance.csv', index=False)
print('top features', [(names[i], float(importances[i])) for i in order], flush=True)
df['pred_snaps'] = np.expm1(model.predict(X))
os.makedirs(os.environ.get('NFL_OUTPUT_DIR', 'output'), exist_ok=True)
df.to_csv(os.environ.get('NFL_OUTPUT_DIR', 'output') + '/nfl_predictions.csv', index=False)
