import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # 禁止弹出图形窗口
import matplotlib.pyplot as plt
import numpy as np

print("1. 开始加载数据...")
df = pd.read_csv('data/cleaned.csv')
print(f"2. 数据加载成功，形状: {df.shape}")

y_orig = df['selling_price']
y_log = np.log1p(y_orig)

print(f"3. 原始价格范围: {y_orig.min():.2f} - {y_orig.max():.2f} (lakhs INR)")
print(f"4. 对数价格范围: {y_log.min():.2f} - {y_log.max():.2f}")

print("5. 开始绘制图形...")
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(y_orig, bins=50, edgecolor='black', color='skyblue')
axes[0].set_title('Original Selling Price')
axes[0].set_xlabel('Price (lakhs INR)')
axes[0].set_ylabel('Frequency')

axes[1].hist(y_log, bins=50, edgecolor='black', color='lightgreen')
axes[1].set_title('Log(1+Price)')
axes[1].set_xlabel('log(1+Price)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
# 保存到 plots 目录（确保该目录存在）
os.makedirs('plots', exist_ok=True)
output_path = 'plots/target_distribution.png'
plt.savefig(output_path, dpi=150)
print(f"6. 图形已保存至 {output_path}")