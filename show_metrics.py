import json
import glob
import pandas as pd

data = []
for f in glob.glob('metrics/test_*.json'):
    model = f.replace('metrics/test_', '').replace('.json', '')
    with open(f, 'r') as fp:
        d = json.load(fp)
    rmse = d.get('test_rmse') or d.get('rmse')
    mae = d.get('test_mae') or d.get('mae')
    r2 = d.get('test_r2') or d.get('r2')
    data.append({'Model': model, 'RMSE': rmse, 'MAE': mae, 'R²': r2})

df = pd.DataFrame(data)
print(df.to_string())