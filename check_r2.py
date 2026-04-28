import os
import numpy as np
import joblib
import yaml
from sklearn.metrics import r2_score

project_root = r"C:\Users\20829\Desktop\rengongzhineng"

# 加载数据
X_train = np.load(os.path.join(project_root, 'data', 'features', 'X_train_linear.npy'), allow_pickle=True)
y_train = np.load(os.path.join(project_root, 'data', 'features', 'y_train_linear.npy'), allow_pickle=True)
X_val = np.load(os.path.join(project_root, 'data', 'features', 'X_val_linear.npy'), allow_pickle=True)
y_val = np.load(os.path.join(project_root, 'data', 'features', 'y_val_linear.npy'), allow_pickle=True)
X_test = np.load(os.path.join(project_root, 'data', 'features', 'X_test_linear.npy'), allow_pickle=True)
y_test = np.load(os.path.join(project_root, 'data', 'features', 'y_test_linear.npy'), allow_pickle=True)

print(f"训练集大小: {X_train.shape[0]}")
print(f"验证集大小: {X_val.shape[0]}")
print(f"测试集大小: {X_test.shape[0]}")

# 加载模型
model = joblib.load(os.path.join(project_root, 'models', 'linear_model.pkl'))

# 预测
y_train_pred = model.predict(X_train)
y_val_pred = model.predict(X_val)
y_test_pred = model.predict(X_test)

# 加载参数判断是否做了对数变换
with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    params = yaml.safe_load(f)
prep = params['preprocessing']

if prep.get('log_transform_target', True):
    y_train_orig = np.expm1(y_train)
    y_train_pred_orig = np.expm1(y_train_pred)
    y_val_orig = np.expm1(y_val)
    y_val_pred_orig = np.expm1(y_val_pred)
    y_test_orig = np.expm1(y_test)
    y_test_pred_orig = np.expm1(y_test_pred)
else:
    y_train_orig = y_train
    y_train_pred_orig = y_train_pred
    y_val_orig = y_val
    y_val_pred_orig = y_val_pred
    y_test_orig = y_test
    y_test_pred_orig = y_test_pred

print(f"训练集 R²: {r2_score(y_train_orig, y_train_pred_orig):.4f}")
print(f"验证集 R²: {r2_score(y_val_orig, y_val_pred_orig):.4f}")
print(f"测试集 R²: {r2_score(y_test_orig, y_test_pred_orig):.4f}")

if r2_score(y_test_orig, y_test_pred_orig) > r2_score(y_train_orig, y_train_pred_orig):
    print("\n⚠️ 警告：测试集 R² 大于训练集 R²，数据划分可能有问题！")
else:
    print("\n✅ 正常：训练集 R² >= 测试集 R²")