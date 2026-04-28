import os
import yaml
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

plots_dir = os.path.join(project_root, 'plots')
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(os.path.join(project_root, 'metrics'), exist_ok=True)

# ================== 加载测试集 ==================
test_path = os.path.join(project_root, 'data', 'features', 'X_test_mlp.npy')
if not os.path.exists(test_path):
    raise FileNotFoundError(f"测试集文件不存在，请先运行 learn_mlp.py: {test_path}")

X_test = np.load(test_path, allow_pickle=True)
y_test = np.load(os.path.join(project_root, 'data', 'features', 'y_test_mlp.npy'), allow_pickle=True)

print(f"原始 X_test 类型: {X_test.dtype}")
print(f"原始 X_test 形状: {X_test.shape}")

# ================== 数据验证和转换 ==================
# 检查并转换非数值类型
def convert_to_numeric(arr):
    """将数组中的非数值元素转换为数值"""
    if arr.dtype == np.object_:
        # 尝试转换为 float
        try:
            arr = arr.astype(np.float32)
        except (ValueError, TypeError):
            print("警告：存在无法转换为数值的数据，尝试每行处理")
            # 手动转换每行
            arr_numeric = np.zeros(arr.shape, dtype=np.float32)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    val = arr[i, j]
                    if val is None or (isinstance(val, float) and np.isnan(val)):
                        arr_numeric[i, j] = 0.0
                    elif isinstance(val, (int, float)):
                        arr_numeric[i, j] = float(val)
                    else:
                        try:
                            arr_numeric[i, j] = float(val)
                        except (ValueError, TypeError):
                            arr_numeric[i, j] = 0.0
            arr = arr_numeric
    return arr

X_test = convert_to_numeric(X_test)
y_test = convert_to_numeric(y_test)

print(f"转换后 X_test 类型: {X_test.dtype}")
print(f"转换后 X_test 形状: {X_test.shape}")

# 检查 NaN 值
if np.isnan(X_test).any():
    print(f"警告：X_test 中存在 {np.isnan(X_test).sum()} 个 NaN 值，将填充为 0")
    X_test = np.nan_to_num(X_test, nan=0.0)

if np.isnan(y_test).any():
    print(f"警告：y_test 中存在 NaN 值，将填充为 0")
    y_test = np.nan_to_num(y_test, nan=0.0)

print(f"最终 X_test 数据类型: {X_test.dtype}")
print(f"最终 X_test 形状: {X_test.shape}")

# ================== 加载模型 ==================
model = tf.keras.models.load_model(
    os.path.join(project_root, 'models', 'mlp_model.h5'),
    compile=False
)

y_pred = model.predict(X_test).flatten()

with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)
prep = params['preprocessing']

if prep.get('log_transform_target', True):
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)
else:
    y_test_orig = y_test
    y_pred_orig = y_pred

# 处理可能的 NaN 或 Inf
y_test_orig = np.nan_to_num(y_test_orig, nan=0.0, posinf=0.0, neginf=0.0)
y_pred_orig = np.nan_to_num(y_pred_orig, nan=0.0, posinf=0.0, neginf=0.0)

# ================== 计算指标 ==================
metrics = {
    'test_rmse': float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))),
    'test_mae': float(mean_absolute_error(y_test_orig, y_pred_orig)),
    'test_r2': float(r2_score(y_test_orig, y_pred_orig))
}
with open(os.path.join(project_root, 'metrics', 'test_mlp.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("MLP 测试完成，指标：", metrics)

# ================== 可视化 ==================
# 1. 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_test_orig, y_pred_orig, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_test_orig.min(), y_test_orig.max()], [y_test_orig.min(), y_test_orig.max()], 'r--', lw=2)
plt.xlabel('True Values (Lakhs INR)')
plt.ylabel('Predictions (Lakhs INR)')
plt.title(f'MLP: Test Set (R² = {metrics["test_r2"]:.4f})')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'mlp_test_pred_vs_true.png'), dpi=150)
plt.close()

# 2. 残差直方图
residuals = y_test_orig - y_pred_orig
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals (Lakhs INR)')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (MLP, Test)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'mlp_test_residuals.png'), dpi=150)
plt.close()

print("测试完成")