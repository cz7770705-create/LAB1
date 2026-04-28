import os
import glob
from tensorflow.python.summary.summary_iterator import summary_iterator

# 查找事件文件
event_files = glob.glob('logs/neural/fit/events.out.tfevents.*')
if not event_files:
    print("找不到事件文件！请先运行神经网络训练。")
    exit()

event_file = event_files[0]
print(f"检查文件: {event_file}")

found_scalars = False
for event in summary_iterator(event_file):
    if event.step > 0 and len(event.summary.value) > 0:
        val = event.summary.value[0]
        print(f"Step {event.step}: {val.tag} = {val.simple_value:.4f}")
        found_scalars = True
        if event.step >= 5:  # 只打印前5个
            break

if not found_scalars:
    print("❌ 事件文件中没有找到标量数据。")
else:
    print("✅ 事件文件正常，TensorBoard 应该能显示。")