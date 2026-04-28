import numpy as np
import pandas as pd
import pickle
import os
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from tensorboardX import SummaryWriter
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# 项目路径
project_root = r"C:\Users\20829\Desktop\rengongzhineng"
log_dir = os.path.join(project_root, 'logs', 'tensorboardX')
os.makedirs(log_dir, exist_ok=True)

writer = SummaryWriter(log_dir)

# 加载数据
def clean_tech_features(df, cols):
    for col in cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: float(re.match(r'^\s*-?\d+\.?\d*', str(x)).group()) 
                                   if pd.notna(x) and re.match(r'^\s*-?\d+\.?\d*', str(x)) else np.nan)
    return df

df = pd.read_csv(os.path.join(project_root, 'data', 'cleaned.csv'))
df = clean_tech_features(df, ['engine', 'max_power', 'torque', 'mileage'])

with open(os.path.join(project_root, 'params.yaml'), 'r', encoding='utf-8') as f:
    import yaml
    params = yaml.safe_load(f)

prep = params['preprocessing']

available_numeric = [col for col in prep['numeric_features'] if col in df.columns]
available_categorical = [col for col in prep['categorical_features'] if col in df.columns]
X = df[available_numeric + available_categorical].copy()
y = df[prep['target']].copy()

# 填充缺失值
for col in available_numeric:
    if col in X.columns:
        X[col] = SimpleImputer(strategy='median').fit_transform(X[[col]]).ravel()
for col in available_categorical:
    if col in X.columns:
        X[col] = SimpleImputer(strategy='most_frequent').fit_transform(X[[col]]).ravel()

X = X.dropna()
y = y.loc[X.index]

# 对数变换
if prep.get('log_transform_target', True):
    y = np.log1p(y)

# One-Hot 编码
X_encoded = pd.get_dummies(X, columns=available_categorical, drop_first=True)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_encoded)

# 划分数据集
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=prep['test_size'], random_state=prep['random_state']
)

# 转换为 PyTorch 张量
X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.FloatTensor(y_train).view(-1, 1)
X_val_t = torch.FloatTensor(X_val)
y_val_t = torch.FloatTensor(y_val).view(-1, 1)

train_dataset = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 定义模型
class MLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

model = MLP(X_train.shape[1])
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练并记录到 TensorBoard
print("开始训练...")
for epoch in range(100):
    model.train()
    epoch_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    
    avg_loss = epoch_loss / len(train_loader)
    
    # 验证
    model.eval()
    with torch.no_grad():
        val_output = model(X_val_t)
        val_loss = criterion(val_output, y_val_t).item()
    
    # 记录到 TensorBoard
    writer.add_scalar('Loss/train', avg_loss, epoch)
    writer.add_scalar('Loss/validation', val_loss, epoch)
    
    # 记录权重直方图
    for name, param in model.named_parameters():
        writer.add_histogram(f'Weights/{name}', param, epoch)
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Train Loss = {avg_loss:.4f}, Val Loss = {val_loss:.4f}")

writer.close()
print(f"\n✅ TensorBoard 日志已保存到: {log_dir}")
print("运行以下命令启动 TensorBoard:")
print(f"tensorboard --logdir={log_dir}")