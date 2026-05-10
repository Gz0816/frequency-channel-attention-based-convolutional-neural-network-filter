# FCACNN

本仓库为论文 **Mid-infrared methane standoff sensor using a frequency channel attention based convolutional neural network filter** 的相关源代码整理版本。

项目主要用于中红外甲烷吸收光谱的一维信号去噪。默认训练入口为 `train.py`，使用 `models.train_model.Filter3_1`，即基于一维卷积和频率通道注意力机制的 FCACNN 滤波模型。训练数据需要以 NumPy 数组形式提供成对的含噪光谱和干净标签光谱。

## 论文信息

- 题目：Mid-infrared methane standoff sensor using a frequency channel attention based convolutional neural network filter
- 期刊：Sensors and Actuators B: Chemical, Volume 419, 136371, 2024
- DOI：<https://doi.org/10.1016/j.snb.2024.136371>

## 项目结构

```text
.
|-- train.py                  # 主训练入口
|-- models/
|   |-- train_model.py         # FCACNN 基线模型：Filter3_1
|-- tools/
|   |-- tools.py               # 数据加载、指标计算、绘图和后处理函数
|   |-- csv_to_npy.py          # CSV 转 NPY 辅助脚本
|   `-- split_small.py         # 数据下采样辅助脚本
`-- data_npy/                 # 训练数据目录；大型 .npy 文件默认不提交到 Git
```

## 环境安装

建议使用 Python 3.10 或 3.11，以便和 PyTorch 生态保持较好的兼容性。

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果需要使用 GPU 训练，请根据本机 CUDA 版本安装对应的 PyTorch 版本。可以先从 PyTorch 官网选择合适的安装命令，再安装其余依赖。

## 数据准备

默认训练脚本会读取以下两个文件：

```text
data_npy/train_total.npy
data_npy/label_total.npy
```

数据要求：

- `train_total.npy`：含噪输入光谱
- `label_total.npy`：对应的干净标签光谱
- 数组形状建议为 `(N, 2000)`
- 数据类型建议为 `float32`

当前本地数据文件较大，因此 `.gitignore` 默认忽略 `data_npy/*.npy`。如果需要公开仓库，建议只上传一个小型示例数据集，或者在 README 中说明完整数据集的获取方式。

如果原始数据是 CSV，可以修改 `tools/csv_to_npy.py` 中的路径后运行，或在自己的脚本中调用：

```python
from tools.tools import csv_to_npy

csv_to_npy("input.csv", "output.npy")
```

## 模型训练

准备好数据后，在项目根目录运行：

```powershell
python train.py
```

`train.py` 中的默认配置：

- 模型：`models.train_model.Filter3_1`
- 损失函数：`torch.nn.MSELoss`
- 优化器：Adam
- 学习率：`1e-3`
- 批大小：`64`
- 训练轮数：`100`
- 学习率调度：CosineAnnealingLR

训练结果默认保存到：

```text
outputs/filter3_1_latest.pth
outputs/plots/
outputs/loss.png
```

## 工具脚本

- `tools/tools.py`：包含数据划分、`DataLoader` 构建、SNR/CV 指标计算、绘图、Savitzky-Golay 平滑和小波后处理等函数。
- `tools/csv_to_npy.py`：将 CSV 数据转换为 `.npy` 文件。
- `tools/split_small.py`：按固定间隔对训练集和标签集同步下采样，便于快速实验。

## 发布到 GitHub 前的注意事项

- 大型 `.npy` 数据、模型权重、训练输出图像、缓存文件和论文 PDF 默认会被 `.gitignore` 忽略。
- 如果仓库需要公开，请先确认数据集、论文 PDF 和模型权重是否允许公开分发。
- 如果希望他人复现结果，建议补充小型示例数据、预训练权重或数据获取说明。
- 如果希望他人复用代码，建议在发布前添加明确的开源许可证。

## 引用

如果本项目对你的研究有帮助，请引用对应论文。仓库中已包含 `CITATION.cff`，GitHub 会自动识别并展示引用信息。
