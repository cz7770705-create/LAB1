import os
import re
import yaml
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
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

# 保存标准化器
joblib.dump(scaler, os.path.join(project_root, 'models', 'mlp_scaler.pkl'))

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
np.save(os.path.join(project_root, 'data', 'features', 'X_test_mlp.npy'), X_test, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_test_mlp.npy'), y_test, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'X_val_mlp.npy'), X_val, allow_pickle=True)
np.save(os.path.join(project_root, 'data', 'features', 'y_val_mlp.npy'), y_val, allow_pickle=True)

# ================== 构建模型 ==================
model = Sequential(name="MLP_Model")

model.add(Dense(128, activation='relu', input_shape=(X_train.shape[1],), name='hidden1'))
model.add(BatchNormalization(name='bn1'))
model.add(Dropout(0.3, name='dropout1'))

model.add(Dense(64, activation='relu', name='hidden2'))
model.add(BatchNormalization(name='bn2'))
model.add(Dropout(0.2, name='dropout2'))

model.add(Dense(32, activation='relu', name='hidden3'))
model.add(Dropout(0.1, name='dropout3'))

model.add(Dense(1, name='output'))

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=mlp_params.get('learning_rate', 0.001)),
    loss='mse',
    metrics=['mae']
)

model.summary()

# ================== 回调函数 ==================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=mlp_params.get('patience', 15),
    restore_best_weights=True,
    verbose=1
)
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=mlp_params.get('lr_patience', 5),
    verbose=1
)

callbacks = [early_stop, reduce_lr]

# ================== 训练 ==================
print("开始训练 MLP 模型...")
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=mlp_params.get('epochs', 100),
    batch_size=mlp_params.get('batch_size', 32),
    callbacks=callbacks,
    verbose=1
)

# 保存模型
model.save(os.path.join(project_root, 'models', 'mlp_model.h5'))

# 保存训练历史
with open(os.path.join(project_root, 'models', 'mlp_history.pkl'), 'wb') as f:
    pickle.dump(history.history, f)

# ================== 验证集评估 ==================
y_val_pred = model.predict(X_val).flatten()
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
with open(os.path.join(project_root, 'metrics', 'mlp_metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"MLP 验证集指标：RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")

# ================== 可视化 ==================
# 1. 损失曲线
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('MLP Learning Curves - Loss (MSE)')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(project_root, 'plots', 'mlp_learning_curves.png'), dpi=150)
plt.close()

# 2. MAE 曲线
plt.figure(figsize=(10, 5))
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Validation MAE')
plt.title('MLP Learning Curves - MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(project_root, 'plots', 'mlp_learning_curves_mae.png'), dpi=150)
plt.close()

# 3. 权重直方图
for i, layer in enumerate(model.layers):
    if len(layer.get_weights()) > 0:
        weights = layer.get_weights()[0].flatten()
        plt.figure(figsize=(8, 4))
        plt.hist(weights, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
        plt.title(f'Layer {i} ({layer.name}) Weights Distribution')
        plt.xlabel('Weight value')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(project_root, 'plots', f'mlp_weights_layer{i}.png'), dpi=150)
        plt.close()

# 4. 散点图（验证集）
plt.figure(figsize=(8, 8))
plt.scatter(y_val_orig, y_val_pred_orig, alpha=0.3, edgecolors='k', linewidth=0.5)
min_val = min(y_val_orig.min(), y_val_pred_orig.min())
max_val = max(y_val_orig.max(), y_val_pred_orig.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel('True Values (Lakhs INR)')
plt.ylabel('Predictions (Lakhs INR)')
plt.title(f'MLP: Validation Set (R² = {r2:.4f})')
plt.tight_layout()
plt.savefig(os.path.join(project_root, 'plots', 'mlp_val_pred_vs_true.png'), dpi=150)
plt.close()

# 5. 残差直方图
residuals = y_val_orig - y_val_pred_orig
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals (Lakhs INR)')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (MLP)')
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(project_root, 'plots', 'mlp_val_residuals.png'), dpi=150)
plt.close()

print("MLP 训练完成")
print(f"模型保存至: {os.path.join(project_root, 'models', 'mlp_model.h5')}")