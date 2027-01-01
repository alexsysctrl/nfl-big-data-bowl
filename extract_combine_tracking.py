import pandas as pd
from pathlib import Path

ROOT = Path('/Users/alex/.cache/kagglehub/competitions/nfl-big-data-bowl-2027/nfl-big-data-bowl-2027')
OUT = Path('/Users/alex/Desktop/nfl_data/combine_tracking_features.csv')
path = ROOT / 'combine_tracking.csv'
cols = ['draft_year', 'nfl_id', 's', 'a', 'dis', 'dir', 'drill_name', 'attempt']
df = pd.read_csv(path, usecols=cols)
for col in ['s', 'a', 'dis', 'dir', 'attempt']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
print('tracking rows', len(df), 'players', df['nfl_id'].nunique(), flush=True)
agg = df.groupby('nfl_id').agg(
    tracking_rows=('s', 'size'),
    tracking_speed_mean=('s', 'mean'),
    tracking_speed_max=('s', 'max'),
    tracking_speed_std=('s', 'std'),
    tracking_accel_mean=('a', 'mean'),
    tracking_accel_max=('a', 'max'),
    tracking_distance_mean=('dis', 'mean'),
    tracking_distance_max=('dis', 'max'),
    tracking_direction_std=('dir', 'std'),
    tracking_drills=('drill_name', 'nunique'),
    tracking_attempt_max=('attempt', 'max'),
)
agg.to_csv(OUT)
print('wrote', OUT, 'rows', len(agg), flush=True)
print(agg.describe().to_string(), flush=True)
