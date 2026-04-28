import os
import re
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)

prep = params['preprocessing']
mlp_params = params.get('mlp', {})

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

tech_cols = ['engine', 'max_power', 'torque', 'mileage']
df = clean_tech_features(df, tech_cols)

available_numeric = [col for col in prep['numeric_features'] if col in df.columns]
available_categorical = [col for col in prep['categorical_features'] if col in df.columns]

X = df[available_numeric + available_categorical].copy()
y = df[prep['target']].copy()

# 缺失值处理
for col in available_numeric:
    if col in X.columns:
        X[col] = SimpleImputer(strategy='median').fit_transform(X[[col]]).ravel()
for col in available_categorical:
    if col in X.columns:
        X[col] = SimpleImputer(strategy='most_frequent').fit_transform(X[[col]]).ravel()

X = X.dropna()
y = y.loc[X.index]

if prep.get('log_transform_target', True):
    y = np.log1p(y)

# One-Hot 编码
X_encoded = pd.get_dummies(X, columns=available_categorical, drop_first=True)

# ================== 3折交叉验证（MLP 训练较慢，使用3折）==================
kf = KFold(n_splits=3, shuffle=True, random_state=42)
rmse_list, mae_list, r2_list = [], [], []
fold = 1

for train_idx, val_idx in kf.split(X_encoded):
    X_train, X_val = X_encoded.iloc[train_idx], X_encoded.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # 标准化（每折独立标准化，避免数据泄露）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # 构建模型
    model = Sequential([
        Dense(128, activation='relu', input_shape=(X_train_scaled.shape[1],)),
        BatchNormalization(),
        Dropout(0.3),
        Dense(64, activation='relu'),
        BatchNormalization(),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    model.fit(X_train_scaled, y_train, validation_data=(X_val_scaled, y_val),
              epochs=50, batch_size=32, callbacks=[early_stop], verbose=0)

    y_pred = model.predict(X_val_scaled).flatten()

    if prep.get('log_transform_target', True):
        y_val_orig = np.expm1(y_val)
        y_pred_orig = np.expm1(y_pred)
    else:
        y_val_orig = y_val
        y_pred_orig = y_pred

    rmse = np.sqrt(mean_squared_error(y_val_orig, y_pred_orig))
    mae = mean_absolute_error(y_val_orig, y_pred_orig)
    r2 = r2_score(y_val_orig, y_pred_orig)

    rmse_list.append(rmse)
    mae_list.append(mae)
    r2_list.append(r2)

    print(f"Fold {fold} - RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.4f}")
    fold += 1

# ================== 保存交叉验证结果 ==================
cv_metrics = {
    'mean_rmse': float(np.mean(rmse_list)),
    'std_rmse': float(np.std(rmse_list)),
    'mean_mae': float(np.mean(mae_list)),
    'std_mae': float(np.std(mae_list)),
    'mean_r2': float(np.mean(r2_list)),
    'std_r2': float(np.std(r2_list))
}

os.makedirs(os.path.join(project_root, 'metrics'), exist_ok=True)
with open(os.path.join(project_root, 'metrics', 'mlp_cv.json'), 'w') as f:
    json.dump(cv_metrics, f, indent=2)

print("\n===== 3-Fold Cross-Validation Summary =====")
print(f"RMSE: {cv_metrics['mean_rmse']:.2f} ± {cv_metrics['std_rmse']:.2f}")
print(f"MAE:  {cv_metrics['mean_mae']:.2f} ± {cv_metrics['std_mae']:.2f}")
print(f"R²:   {cv_metrics['mean_r2']:.4f} ± {cv_metrics['std_r2']:.4f}")

# ================== 可视化 ==================
plt.figure(figsize=(8, 5))
plt.bar(range(1, 4), rmse_list, tick_label=[f'Fold {i}' for i in range(1, 4)], color='skyblue')
plt.xlabel('Fold')
plt.ylabel('RMSE')
plt.title('MLP Cross-Validation RMSE per Fold (3-fold)')
plt.tight_layout()
os.makedirs(os.path.join(project_root, 'plots'), exist_ok=True)
plt.savefig(os.path.join(project_root, 'plots', 'mlp_cv_rmse.png'), dpi=150)
plt.close()

print("交叉验证完成")