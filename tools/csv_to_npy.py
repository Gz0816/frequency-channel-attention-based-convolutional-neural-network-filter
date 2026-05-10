import os
import pandas as pd
import numpy as np

# ===== 路径配置 =====
'''
label_260108.csv
test_1hour_260108.csv
test_fit_260108.csv
train_260108.csv
'''
BASE_DIR = r"D:\python_learn\kan_pinn\dataset260108"
csv_name = "label_260108.csv"      # 改成你要转的
npy_name = "label_total.npy"

csv_path = os.path.join(BASE_DIR, csv_name)
npy_path = os.path.join(BASE_DIR, npy_name)

# ===== 读取 CSV =====
df = pd.read_csv(csv_path)

# 如果 CSV 第一列是 index / 时间戳，可以删掉
# df = df.iloc[:, 1:]

# ===== 转 numpy =====
data = df.values.astype(np.float32)

print("CSV shape:", df.shape)
print("NPY shape:", data.shape)

# ===== 保存 =====
np.save(npy_path, data)
print("✅ 已保存:", npy_path)
