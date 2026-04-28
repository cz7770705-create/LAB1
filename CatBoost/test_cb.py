# CatBoost/test_cb.py
import os
import re
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

plots_dir = os.path.join(project_root, 'plots')
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(os.path.join(project_root, 'metrics'), exist_ok=True)

def clean_tech_features(df, cols):
    for col in cols:
        if col not in df.columns:
            continue
        def extract_num(x):
            if pd.isna(x):
                return np.nan
            match = re.match(r'^\s*-?\d+\.?\d*', str(x))
            if match:
                return float(match.group())
            return np.nan
        df[col] = df[col].apply(extract_num)
    return df

with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)

prep = params['preprocessing']

df = pd.read_csv(os.path.join(project_root, 'data', 'cleaned.csv'))

tech_cols = ['engine', 'max_power', 'torque', 'mileage']
df = clean_tech_features(df, tech_cols)

available_numeric = [col for col in prep['numeric_features'] if col in df.columns]
available_categorical = [col for col in prep['categorical_features'] if col in df.columns]
X = df[available_numeric + available_categorical]
y = df[prep['target']]

numeric_imputer = SimpleImputer(strategy='median')
X[available_numeric] = numeric_imputer.fit_transform(X[available_numeric])

categorical_imputer = SimpleImputer(strategy='most_frequent')
X[available_categorical] = categorical_imputer.fit_transform(X[available_categorical])

X = X.dropna()
y = y.loc[X.index]

if prep.get('log_transform_target', True):
    y = np.log1p(y)

_, X_test, _, y_test = train_test_split(
    X, y, test_size=prep['test_size'], random_state=prep['random_state']
)

model = CatBoostRegressor()
model.load_model(os.path.join(project_root, 'models', 'catboost_model.cbm'))

y_pred = model.predict(X_test)

if prep.get('log_transform_target', True):
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)
else:
    y_test_orig = y_test
    y_pred_orig = y_pred

metrics = {
    'test_rmse': float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))),
    'test_mae': float(mean_absolute_error(y_test_orig, y_pred_orig)),
    'test_r2': float(r2_score(y_test_orig, y_pred_orig))
}
with open(os.path.join(project_root, 'metrics', 'test_catboost.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("CatBoost 测试完成，指标：", metrics)

# 特征重要性图
importance = model.get_feature_importance()
feature_names = X.columns.tolist()
sorted_idx = np.argsort(importance)[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importance)), sorted_importance, align='center')
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title('CatBoost Feature Importance (Test Set)')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'catboost_test_importance.png'), dpi=150)
plt.close()

# 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_test_orig, y_pred_orig, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_test_orig.min(), y_test_orig.max()], [y_test_orig.min(), y_test_orig.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('CatBoost: Test Set')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'catboost_test_pred_vs_true.png'), dpi=150)
plt.close()

# 残差直方图
residuals = y_test_orig - y_pred_orig
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (CatBoost, Test)')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'catboost_test_residuals.png'), dpi=150)
plt.close()

print("测试集图表已保存。")