# generate_tensorboard_style_plots.py
import pickle
import matplotlib.pyplot as plt
import tensorflow as tf
import os

# 加载训练历史
with open('models/mlp_history.pkl', 'rb') as f:
    history = pickle.load(f)

# 加载模型以获取权重
model = tf.keras.models.load_model('models/mlp_model.h5', compile=False)

# 1. 绘制学习曲线（损失和MAE）
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history['loss'], label='Training Loss', color='blue')
ax1.plot(history['val_loss'], label='Validation Loss', color='orange')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss (MSE)')
ax1.set_title('Learning Curves - Loss')
ax1.legend()
ax1.grid(True)

ax2.plot(history['mae'], label='Training MAE', color='blue')
ax2.plot(history['val_mae'], label='Validation MAE', color='orange')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('MAE')
ax2.set_title('Learning Curves - MAE')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('plots/fig12_tensorboard_scalars.png', dpi=150)
plt.close()

# 2. 绘制权重直方图（取第一层的权重）
weights = model.layers[0].get_weights()[0].flatten()
plt.figure(figsize=(8, 5))
plt.hist(weights, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
plt.xlabel('Weight value')
plt.ylabel('Frequency')
plt.title('Layer 0 (Dense) Weights Distribution at Final Epoch')
plt.grid(True, alpha=0.3)
plt.savefig('plots/fig12_tensorboard_histograms.png', dpi=150)
plt.close()

print("✅ TensorBoard 风格图表已生成：")
print("   - plots/fig12_tensorboard_scalars.png")
print("   - plots/fig12_tensorboard_histograms.png")