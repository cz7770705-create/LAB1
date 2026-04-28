import torch
import torch.nn as nn
import numpy as np
from torch.utils.tensorboard import SummaryWriter

# 创建模拟数据
X = np.random.rand(1000, 1).astype(np.float32)
y = (2 * X + 1 + 0.1 * np.random.randn(1000, 1)).astype(np.float32)

X_tensor = torch.from_numpy(X)
y_tensor = torch.from_numpy(y)

# 简单线性模型
model = nn.Sequential(
    nn.Linear(1, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# TensorBoard Writer
writer = SummaryWriter('runs/pytorch_demo')

# 训练并记录
for epoch in range(50):
    optimizer.zero_grad()
    output = model(X_tensor)
    loss = criterion(output, y_tensor)
    loss.backward()
    optimizer.step()
    
    # 记录损失
    writer.add_scalar('Loss/train', loss.item(), epoch)
    
    # 记录权重直方图
    for name, param in model.named_parameters():
        writer.add_histogram(f'Weights/{name}', param, epoch)
    
    if epoch % 10 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.4f}')

writer.close()
print("训练完成！日志保存在 ./runs/pytorch_demo")
print("运行: tensorboard --logdir=runs")