import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# 读取数据
df = pd.read_csv('data/cleaned.csv')
price_rupees = df['selling_price']

# 如果最大值大于 1000（即显然是以卢比为单位），则转换为 lakhs
if price_rupees.max() > 1000:
    price = price_rupees / 100000.0   # 转换为 lakhs
    unit = "lakhs INR"
else:
    price = price_rupees
    unit = "lakhs INR"   # 假设已经是 lakhs

price_log = np.log1p(price)

print(f"价格范围（转换后）: {price.min():.2f} - {price.max():.2f} {unit}")
print(f"log1p 价格范围: {price_log.min():.2f} - {price_log.max():.2f}")

# 绘图
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(price, bins=50, edgecolor='black', color='skyblue')
axes[0].set_title(f'Original Selling Price ({unit})')
axes[0].set_xlabel(f'Price ({unit})')
axes[0].set_ylabel('Frequency')

axes[1].hist(price_log, bins=50, edgecolor='black', color='lightgreen')
axes[1].set_title('Log(1+Price)')
axes[1].set_xlabel('log(1+Price)')
axes[1].set_ylabel('Frequency')

plt.tight_layout()
os.makedirs('plots', exist_ok=True)
output_path = 'plots/correct_target_distribution.png'
plt.savefig(output_path, dpi=150)
print(f"✅ 正确图片已保存至 {output_path}")