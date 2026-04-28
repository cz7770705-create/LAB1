import os
import re
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

# ================== 标准化 ==================
scaler = StandardScaler()
X_encoded[available_numeric] = scaler.fit_transform(X_encoded[available_numeric])
joblib.dump(scaler, os.path.join(project_root, 'models', 'linear_scaler.pkl'))

# ================== 划分数据集：训练集、验证集、测试集 ==================
# ================== 划分数据集：训练集、验证集、测试集（使用分层采样）==================
from sklearn.model_selection import train_test_split

# 将目标变量离散化用于分层
y_discrete = pd.cut(y, bins=10, labels=False)

# 先分出测试集（15%）
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X_encoded, y, test_size=0.15, random_state=42, stratify=y_discrete
)

# 对剩余数据再次分层
y_train_val_discrete = pd.cut(y_train_val, bins=10, labels=False)

# 再分出验证集（训练:验证 = 80:20）
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.2, random_state=42, stratify=y_train_val_discrete
)

print(f"训练集: {X_train.shape[0]} samples")
print(f"验证集: {X_val.shape[0]} samples")
print(f"测试集: {X_test.shape[0]} samples")



# 保存测试集和验证集
# 保存训练集、验证集、测试集
np.save(os.path.join(project_root, 'data', 'features', 'X_train_linear.npy'), X_train, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_train_linear.npy'), y_train, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'X_val_linear.npy'), X_val, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_val_linear.npy'), y_val, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'X_test_linear.npy'), X_test, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_test_linear.npy'), y_test, allow_pickle=True)

# ================== 训练模型 ==================
model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, os.path.join(project_root, 'models', 'linear_model.pkl'))

# ================== 训练集评估 ==================
y_train_pred = model.predict(X_train)
if prep.get('log_transform_target', True):
    y_train_orig = np.expm1(y_train)
    y_train_pred_orig = np.expm1(y_train_pred)
else:
    y_train_orig = y_train
    y_train_pred_orig = y_train_pred

train_rmse = np.sqrt(mean_squared_error(y_train_orig, y_train_pred_orig))
train_mae = mean_absolute_error(y_train_orig, y_train_pred_orig)
train_r2 = r2_score(y_train_orig, y_train_pred_orig)

# ================== 验证集评估 ==================
y_val_pred = model.predict(X_val)
if prep.get('log_transform_target', True):
    y_val_orig = np.expm1(y_val)
    y_val_pred_orig = np.expm1(y_val_pred)
else:
    y_val_orig = y_val
    y_val_pred_orig = y_val_pred

val_rmse = np.sqrt(mean_squared_error(y_val_orig, y_val_pred_orig))
val_mae = mean_absolute_error(y_val_orig, y_val_pred_orig)
val_r2 = r2_score(y_val_orig, y_val_pred_orig)

metrics = {
    'train_rmse': float(train_rmse),
    'train_mae': float(train_mae),
    'train_r2': float(train_r2),
    'val_rmse': float(val_rmse),
    'val_mae': float(val_mae),
    'val_r2': float(val_r2)
}
with open(os.path.join(project_root, 'metrics', 'linear_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"Linear Regression 训练集指标：RMSE={train_rmse:.4f}, MAE={train_mae:.4f}, R²={train_r2:.4f}")
print(f"Linear Regression 验证集指标：RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R²={val_r2:.4f}")

# ================== 可视化 ==================
# 1. 系数图
feature_names = X_encoded.columns.tolist()
coef = model.coef_
abs_coef = np.abs(coef)
sorted_idx = np.argsort(abs_coef)[::-1][:20]
sorted_names = [feature_names[i] for i in sorted_idx]
sorted_coef = coef[sorted_idx]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_coef)), sorted_coef, align='center')
plt.yticks(range(len(sorted_coef)), sorted_names)
plt.xlabel('Coefficient')
plt.title('Top 20 Feature Coefficients (Linear Regression)')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'linear_feature_coefficients.png'), dpi=150)
plt.close()

# 2. 散点图（验证集）
plt.figure(figsize=(8, 8))
plt.scatter(y_val_orig, y_val_pred_orig, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_val_orig.min(), y_val_orig.max()], [y_val_orig.min(), y_val_orig.max()], 'r--', lw=2)
plt.xlabel('True Values (Lakhs INR)')
plt.ylabel('Predictions (Lakhs INR)')
plt.title(f'Linear Regression: Validation Set (R² = {val_r2:.4f})')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'linear_val_pred_vs_true.png'), dpi=150)
plt.close()

# 3. 残差直方图（验证集）
residuals = y_val_orig - y_val_pred_orig
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals (Lakhs INR)')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (Linear Regression)')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'linear_val_residuals.png'), dpi=150)
plt.close()

print("线性回归训练完成")