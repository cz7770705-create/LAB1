import os
import re
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
import joblib

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

os.makedirs(os.path.join(project_root, 'models'), exist_ok=True)
os.makedirs(os.path.join(project_root, 'metrics'), exist_ok=True)
os.makedirs(os.path.join(project_root, 'plots'), exist_ok=True)
os.makedirs(os.path.join(project_root, 'data', 'features'), exist_ok=True)

with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)

prep = params['preprocessing']
tree_params = params['decision_tree']

# ================== 辅助函数：提取数字 ==================
def clean_tech_features(df, cols):
    for col in cols:
        if col in df.columns:
            def extract_num(x):
                if pd.isna(x):
                    return np.nan
                match = re.match(r'^\s*-?\d+\.?\d*', str(x))
                if match:
                    return float(match.group())
                return np.nan
            df[col] = df[col].apply(extract_num)
    return df

# ================== 加载数据 ==================
df = pd.read_csv(os.path.join(project_root, 'data', 'cleaned.csv'))

# 清洗技术特征
tech_cols = ['engine', 'max_power', 'torque', 'mileage']
df = clean_tech_features(df, tech_cols)

available_numeric = [col for col in prep['numeric_features'] if col in df.columns]
available_categorical = [col for col in prep['categorical_features'] if col in df.columns]

X = df[available_numeric + available_categorical].copy()
y = df[prep['target']].copy()

print(f"原始数据量: {len(X)}")

# ================== 缺失值处理 ==================
for col in available_numeric:
    if col in X.columns:
        X[col] = SimpleImputer(strategy='median').fit_transform(X[[col]]).ravel()

for col in available_categorical:
    if col in X.columns:
        X[col] = SimpleImputer(strategy='most_frequent').fit_transform(X[[col]]).ravel()

X = X.dropna()
y = y.loc[X.index]
print(f"处理后数据量: {len(X)}")

# ================== 目标变量对数变换 ==================
if prep.get('log_transform_target', True):
    y = np.log1p(y)

# ================== One-Hot 编码 ==================
X_encoded = pd.get_dummies(X, columns=available_categorical, drop_first=True)

# ================== 划分数据集：训练集、验证集、测试集 ==================
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_encoded, y, test_size=0.15, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, random_state=42
)

print(f"训练集: {X_train.shape[0]} samples")
print(f"验证集: {X_val.shape[0]} samples")
print(f"测试集: {X_test.shape[0]} samples")

# 保存测试集和验证集
np.save(os.path.join(project_root, 'data', 'features', 'X_test_tree.npy'), X_test, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_test_tree.npy'), y_test, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'X_val_tree.npy'), X_val, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_val_tree.npy'), y_val, allow_pickle=True)

# ================== 训练模型 ==================
model = DecisionTreeRegressor(
    max_depth=tree_params['max_depth'],
    min_samples_split=tree_params['min_samples_split'],
    random_state=tree_params['random_state']
)
model.fit(X_train, y_train)

# 保存模型
joblib.dump(model, os.path.join(project_root, 'models', 'tree_model.pkl'))

# ================== 验证集评估 ==================
y_val_pred = model.predict(X_val)
if prep.get('log_transform_target', True):
    y_val_orig = np.expm1(y_val)
    y_val_pred_orig = np.expm1(y_val_pred)
else:
    y_val_orig = y_val
    y_val_pred_orig = y_val_pred

rmse = np.sqrt(mean_squared_error(y_val_orig, y_val_pred_orig))
mae = mean_absolute_error(y_val_orig, y_val_pred_orig)
r2 = r2_score(y_val_orig, y_val_pred_orig)

metrics = {'val_rmse': float(rmse), 'val_mae': float(mae), 'val_r2': float(r2)}
with open(os.path.join(project_root, 'metrics', 'tree_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"Decision Tree 验证集指标：RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")

# ================== 可视化 ==================
# 1. 特征重要性
feature_names = X_encoded.columns.tolist()
importance = model.feature_importances_
sorted_idx = np.argsort(importance)[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_importance = importance[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_importance)), sorted_importance, align='center')
plt.yticks(range(len(sorted_importance)), sorted_names)
plt.xlabel('Feature Importance')
plt.title('Top 20 Feature Importances (Decision Tree)')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'tree_feature_importance.png'), dpi=150)
plt.close()

# 2. 决策树前几层可视化
plt.figure(figsize=(20, 10))
plot_tree(model, max_depth=3, feature_names=feature_names, filled=True, rounded=True)
plt.title('Decision Tree First Few Nodes')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'tree_first_nodes.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. 散点图（验证集）
plt.figure(figsize=(8, 8))
plt.scatter(y_val_orig, y_val_pred_orig, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_val_orig.min(), y_val_orig.max()], [y_val_orig.min(), y_val_orig.max()], 'r--', lw=2)
plt.xlabel('True Values (Lakhs INR)')
plt.ylabel('Predictions (Lakhs INR)')
plt.title(f'Decision Tree: Validation Set (R² = {r2:.4f})')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'tree_val_pred_vs_true.png'), dpi=150)
plt.close()

# 4. 残差直方图
residuals = y_val_orig - y_val_pred_orig
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals (Lakhs INR)')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Decision Tree)')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'tree_val_residuals.png'), dpi=150)
plt.close()

print("决策树训练完成")