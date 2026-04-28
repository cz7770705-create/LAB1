import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import os

# 加载模型和训练历史（需要先运行了 learn_net.py）
model = tf.keras.models.load_model('models/mlp_model.h5', compile=False)
# 注意：历史对象在 learn_net.py 中已保存为 history，但这里我们直接重新训练一个快速模型？
# 更好的方式：在 learn_net.py 中将 history 保存为文件，例如：
# import pickle
# with open('models/mlp_history.pkl', 'wb') as f:
#     pickle.dump(history.history, f)
# 然后在此处加载。

# 如果您没有保存 history，可以重新运行一个简短的训练（仅用于生成图片，不覆盖模型）
# 但为避免重复训练，建议直接在 learn_net.py 中添加保存 history 的代码后重新运行一次。

# 这里提供备用方案：手动模拟数据（不推荐），更推荐您真正运行一次并保存 history。

# 下面是假设您已经将 history 保存为文件的代码：

import pickle
with open('models/mlp_history.pkl', 'rb') as f:
    history = pickle.load(f)

# 绘制学习曲线
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(history['loss'], label='Training Loss')
ax1.plot(history['val_loss'], label='Validation Loss')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (MSE)')
ax1.set_title('Learning Curves (Loss)')
ax1.legend()
ax1.grid(True)

ax2.plot(history['mae'], label='Training MAE')
ax2.plot(history['val_mae'], label='Validation MAE')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('MAE')
ax2.set_title('Learning Curves (MAE)')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('plots/fig12_learning_curves.png', dpi=150)
plt.close()

# 绘制权重直方图（取所有可训练层）
weights = []
for layer in model.layers:
    if len(layer.get_weights()) > 0:
        w = layer.get_weights()[0].flatten()
        weights.append(w)

fig, axes = plt.subplots(1, len(weights), figsize=(5*len(weights), 4))
if len(weights) == 1:
    axes = [axes]
for i, w in enumerate(weights):
    axes[i].hist(w, bins=50, alpha=0.7, color='steelblue')
    axes[i].set_title(f'Layer {i} Weights')
    axes[i].set_xlabel('Weight value')
    axes[i].set_ylabel('Frequency')
plt.tight_layout()
plt.savefig('plots/fig12_weight_histograms.png', dpi=150)
plt.close()

print("图12所需图片已生成: plots/fig12_learning_curves.png 和 plots/fig12_weight_histograms.png")