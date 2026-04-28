import os
import yaml
import json
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

plots_dir = os.path.join(project_root, 'plots')
os.makedirs(plots_dir, exist_ok=True)
os.makedirs(os.path.join(project_root, 'metrics'), exist_ok=True)

# ================== 加载测试集 ==================
test_path = os.path.join(project_root, 'data', 'features', 'X_test_xgb.npy')
if not os.path.exists(test_path):
    raise FileNotFoundError(f"测试集文件不存在，请先运行 learn_xgb.py: {test_path}")

X_test = np.load(test_path, allow_pickle=True)
y_test = np.load(os.path.join(project_root, 'data', 'features', 'y_test_xgb.npy'), allow_pickle=True)

# ================== 加载模型 ==================
model = xgb.XGBRegressor()
model.load_model(os.path.join(project_root, 'models', 'xgboost_model.json'))

y_pred = model.predict(X_test)

with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)
prep = params['preprocessing']

if prep.get('log_transform_target', True):
    y_test_orig = np.expm1(y_test)
    y_pred_orig = np.expm1(y_pred)
else:
    y_test_orig = y_test
    y_pred_orig = y_pred

# ================== 计算指标 ==================
metrics = {
    'test_rmse': float(np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))),
    'test_mae': float(mean_absolute_error(y_test_orig, y_pred_orig)),
    'test_r2': float(r2_score(y_test_orig, y_pred_orig))
}
with open(os.path.join(project_root, 'metrics', 'test_xgb.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print("XGBoost 测试完成，指标：", metrics)

# ================== 可视化 ==================
# 1. 特征重要性
importance = model.feature_importances_
sorted_idx = np.argsort(importance)[::-1][:20]

plt.figure(figsize=(10, 6))
plt.barh(range(len(sorted_idx)), importance[sorted_idx], align='center')
plt.yticks(range(len(sorted_idx)), [f'f{i}' for i in sorted_idx])
plt.xlabel('Feature Importance')
plt.title('XGBoost Feature Importance (Test Set)')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'xgb_test_importance.png'), dpi=150)
plt.close()

# 2. 散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_test_orig, y_pred_orig, alpha=0.3, edgecolors='k', linewidth=0.5)
plt.plot([y_test_orig.min(), y_test_orig.max()], [y_test_orig.min(), y_test_orig.max()], 'r--', lw=2)
plt.xlabel('True Values (Lakhs INR)')
plt.ylabel('Predictions (Lakhs INR)')
plt.title(f'XGBoost: Test Set (R² = {metrics["test_r2"]:.4f})')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'xgb_test_pred_vs_true.png'), dpi=150)
plt.close()

# 3. 残差直方图
residuals = y_test_orig - y_pred_orig
plt.figure(figsize=(8, 6))
plt.hist(residuals, bins=50, edgecolor='k', alpha=0.7, color='coral')
plt.xlabel('Residuals (Lakhs INR)')
plt.ylabel('Frequency')
plt.title('Residuals Distribution (XGBoost, Test)')
plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'xgb_test_residuals.png'), dpi=150)
plt.close()

print("测试完成")