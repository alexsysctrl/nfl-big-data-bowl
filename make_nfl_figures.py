import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

root = Path(os.environ.get('NFL_DATA_DIR', 'data'))
importance = pd.read_csv(root / 'feature_importance.csv').sort_values('importance', ascending=True).tail(15)
metrics = pd.DataFrame({
    'weight': [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.75, 1.0],
    'mae': [271.69269928382755, 252.86086560563746, 235.43767429727617, 219.05512840757265,
            208.1596575168935, 199.2777072923547, 192.84808421716, 189.60183976681267,
            190.13460200927418, 193.65739956286794, 202.0327729556579, 287.794605687014,
            390.62716356178237],
})
metrics.to_csv(root / 'blend_metrics.csv', index=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6.5), dpi=150)
fig.patch.set_facecolor('white')
ax1.barh(importance.feature, importance.importance, color='#2563eb')
ax1.set_xlabel('Random-forest feature importance')
ax1.set_title('NFL baseline: draft position dominates')
ax1.grid(axis='x', alpha=0.2)
ax2.plot(metrics.weight, metrics.mae, marker='o', color='#dc2626')
ax2.axvline(0.35, color='#0f172a', linestyle='--', linewidth=1)
ax2.text(0.35, 205, 'best measured blend: 0.35\nMAE 189.60 vs 271.69 mean', fontsize=10,
         ha='center', color='#0f172a')
ax2.set_xlabel('Weight on XGBoost log prediction (rest is train-mean log prediction)')
ax2.set_ylabel('MAE in career snaps on 2025 holdout')
ax2.set_title('Blend weight vs snap error')
ax2.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(root / 'nfl_analysis.png', bbox_inches='tight')
print('wrote', root / 'nfl_analysis.png')
