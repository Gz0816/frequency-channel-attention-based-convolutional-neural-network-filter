# 传入npy文件
import os

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

# ===== 路径配置 =====
'''
label_260108.csv
test_1hour_260108.csv
test_fit_260108.csv
train_260108.csv
'''
#csv_to_npy
def csv_to_npy(csv_name, npy_name):
    # ===== 读取 CSV =====
    df = pd.read_csv(csv_name)

    # 如果 CSV 第一列是 index / 时间戳，可以删掉
    # df = df.iloc[:, 1:]

    # ===== 转 numpy =====
    data = df.values.astype(np.float32)

    print("CSV shape:", df.shape)
    print("NPY shape:", data.shape)

    # ===== 保存 =====
    np.save(npy_name, data)
    print("✅ 已保存:", npy_name)
    return npy_name

#划分训练数据和测试数据
#暂时按照4：1
def split_train_test(
        data_path,
        label_path,
        train_ratio=0.8,
        seed=42,
        shuffle=True
):
    """
    从 npy 文件划分训练集 / 测试集

    Args:
        data_path (str): train.npy 路径
        label_path (str): label.npy 路径
        train_ratio (float): 训练集比例，如 0.8
        seed (int): 随机种子
        shuffle (bool): 是否打乱

    Returns:
        X_train, y_train, X_test, y_test
    """

    # ===== 1️⃣ 读取数据 =====
    X = np.load(data_path)
    y = np.load(label_path)

    assert len(X) == len(y), "❌ data 和 label 数量不一致"

    N = len(X)

    # ===== 2️⃣ 生成索引 =====
    indices = np.arange(N)

    if shuffle:
        np.random.seed(seed)
        np.random.shuffle(indices)

    # ===== 3️⃣ 划分 =====
    train_size = int(N * train_ratio)
    train_idx = indices[:train_size]
    test_idx = indices[train_size:]

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    return X_train, y_train, X_test, y_test  # ... (build_dataloader 保持不变) ...

    """
    从 numpy 数据构建 train / test DataLoader

    Returns:
        train_loader, test_loader
    """
#返回 训练数据集和测试数据集
def build_dataloader(
        X_train,
        y_train,
        X_test,
        y_test,
        batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0
):
    # ===== Train =====
    x_train = torch.from_numpy(X_train).float()
    y_train = torch.from_numpy(y_train).float()

    if x_train.dim() == 2:
        x_train = x_train.unsqueeze(1)  # (N, 1, L)

    train_dataset = TensorDataset(x_train, y_train)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers
    )

    # ===== Test =====
    x_test = torch.from_numpy(X_test).float()
    y_test = torch.from_numpy(y_test).float()

    if x_test.dim() == 2:
        x_test = x_test.unsqueeze(1)

    test_dataset = TensorDataset(x_test, y_test)

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # ❗ 测试集一般不打乱
        drop_last=False,
        num_workers=num_workers
    )

    return train_loader, test_loader

# 测试数据集构建
def test_data(
        noisy_npy,
        label_npy
):
    # ===== 1️⃣ 读取数据 =====
    X = np.load(noisy_npy)
    Y = np.load(label_npy)
    assert len(X) == len(Y), "❌ data 和 label 数量不一致"
    # ===== 2️⃣ 基线校正 (新增) =====
    # X[:, 0:1] 取出第一列并保持维度为 (N, 1)
    # 利用广播机制，让每一行的所有数据减去该行的第一个值
    X = X - X[:, 0:1]

    # X+=0.063
    return X,Y






# === 4. 修改后的指标计算 (解决低浓度 SNR 问题) ===
def calculate_kan_metrics(model, device, noisy_data, clean_labels, batch_size=64,base=1,verbose=True):
    model.eval()
    all_preds = []

    if not isinstance(noisy_data, torch.Tensor):
        x_tensor = torch.from_numpy(noisy_data).float()
    else:
        x_tensor = noisy_data.float()

    dataset = TensorDataset(x_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # print("📊 计算最终指标...")
    with torch.no_grad():
        for batch in loader:
            batch_x = batch[0].to(device)
            if batch_x.dim() == 2:
                batch_x = batch_x.unsqueeze(1)
            preds = model(batch_x)
            if isinstance(preds, tuple):
                preds = preds[0]
            if preds.dim() == 3:
                preds = preds.squeeze(1)
            # 添加矫正系数
            preds = preds * base
            all_preds.append(preds.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0).squeeze()
    clean_labels = clean_labels.squeeze()

    # --- SNR 计算 ---
    signal_power = np.sum(clean_labels ** 2, axis=1)
    residue_power = np.sum((clean_labels - all_preds) ** 2, axis=1)
    residue_power[residue_power == 0] = 1e-12
    snr_per_sample = 10 * np.log10(signal_power / residue_power)

    # 1. 全局平均 SNR (会被低浓度拉低)
    avg_snr_global = np.mean(snr_per_sample)

    # 2. 【关键优化】有效浓度区域 SNR (模拟 "High Performance" 区域)
    # 计算每个样本的信号幅值 (P2P)
    amplitudes = np.max(clean_labels, axis=1) - np.min(clean_labels, axis=1)
    max_amp = np.max(amplitudes)
    # 设定阈值：只统计浓度大于 10% 满量程的样本 (排除极低浓度噪声干扰)
    threshold_amp = max_amp * 0.10
    valid_indices = np.where(amplitudes > threshold_amp)[0]

    if len(valid_indices) > 0:
        avg_snr_effective = np.mean(snr_per_sample[valid_indices])
    else:
        avg_snr_effective = 0.0

    # --- CV 计算 ---
    clean_p2p = np.max(clean_labels, axis=1) - np.min(clean_labels, axis=1)
    high_conc_indices = np.where(clean_p2p > (np.max(clean_p2p) * 0.90))[0]

    if len(high_conc_indices) > 0:
        target_preds = all_preds[high_conc_indices]
        pred_p2p = np.max(target_preds, axis=1) - np.min(target_preds, axis=1)
        mu = np.mean(pred_p2p)
        sigma = np.std(pred_p2p, ddof=1)
        cv_permille = (sigma / mu) * 1000 if mu != 0 else float('inf')
    else:
        cv_permille = 0.0

    # print("-" * 50)
    # print(f"Global Avg SNR (All):      {avg_snr_global:.2f} dB")
    # print(f"Effective SNR (>10% Conc): {avg_snr_effective:.2f} dB  <-- 论文对比看这个!")
    # print(f"C.V. (Stability):          {cv_permille:.2f} ‰")
    if verbose:
        print(f"{avg_snr_global:.2f}dB  {cv_permille:.2f}‰")
    # print("-" * 50)

    return avg_snr_effective, cv_permille

# 修改的竖状绘图
def plot(model, device, noisy_data, clean_data, sample_indices, save_dir="results_img_kan", global_cv=None,base=1):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 确保 sample_indices 是列表
    if isinstance(sample_indices, int):
        sample_indices = [sample_indices]

    # 过滤掉非法的索引（防止越界）
    valid_indices = [i for i in sample_indices if i < len(noisy_data)]
    num_plots = len(valid_indices)

    if num_plots == 0:
        print("⚠️ 没有有效的索引，跳过绘图")
        return

    model.eval()
    plt.ioff()

    # =======================================================
    # 【核心修改】创建包含多个子图的大画布
    # nrows=num_plots, ncols=1 表示竖着排
    # figsize=(10, 4 * num_plots) 根据图片数量自动拉长画布高度
    # =======================================================
    fig, axes = plt.subplots(nrows=num_plots, ncols=1, figsize=(10, 4 * num_plots), dpi=120)

    # 如果只有一个图，axes 不是列表，需要手动变成列表方便循环
    if num_plots == 1:
        axes = [axes]

    with torch.no_grad():
        # 使用 zip 同时遍历 "画板(ax)" 和 "数据索引(idx)"
        for ax, idx in zip(axes, valid_indices):

            # --- 1. 数据准备 ---
            noisy_sample = noisy_data[idx]
            clean_sample = clean_data[idx]

            if noisy_sample.ndim == 1:
                inp = noisy_sample.reshape(1, 1, -1)
            else:
                inp = noisy_sample.reshape(1, 1, -1)

            tensor_in = torch.from_numpy(inp).float().to(device)
            pred = model(tensor_in)
            if isinstance(pred, tuple):
                pred = pred[0]
            if pred.dim() == 3:
                pred = pred.squeeze(1)            # 添加矫正系数
            pred = pred * base

            pred_curve = pred.cpu().numpy().squeeze()
            clean_curve = clean_sample.squeeze()
            noisy_curve = noisy_sample.squeeze()

            # --- 2. 计算 SNR ---
            signal_power = np.sum(clean_curve ** 2)
            noise_power = np.sum((clean_curve - pred_curve) ** 2)
            snr_val = 10 * np.log10(signal_power / noise_power) if noise_power != 0 else float('inf')

            # --- 3. 在子图 ax 上绘制 (注意这里用 ax.plot 而不是 plt.plot) ---
            ax.plot(clean_curve, label="Clean (Label)", color='green', linewidth=1.5, alpha=0.9)
            ax.plot(noisy_curve, label="Input (Noisy)", color='lightgray', alpha=0.7, linewidth=0.8, zorder=0)
            ax.plot(pred_curve, label="Denoised (Pred)", color='red', linestyle='--', linewidth=1.2)

            # 设置子图标题和标签
            title_str = f"Sample {idx} Result"
            metrics_str = f"SNR: {snr_val:.2f} dB"
            if global_cv is not None:
                metrics_str += f" | Global C.V.: {global_cv:.2f} ‰"

            ax.set_title(f"{title_str}\n{metrics_str}", fontsize=12)
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
            # 设置坐标轴标签（可选，只在最下面一个图显示x轴标签会让图更紧凑，这里简单起见每个都加）
            ax.set_ylabel("Amplitude")

    # --- 4. 调整布局并保存一张大图 ---
    plt.xlabel("Samples")  # 给最后一个图加 X 轴标签
    plt.tight_layout()

    # 文件名把索引都拼上去，例如: combined_idx_1_2_3.png
    indices_str = "_".join(map(str, valid_indices))
    # 比如生成: result_idx_3_30_299.png
    file_name = f"idx_{indices_str}.png"
    save_path = os.path.join(save_dir, file_name)

    plt.savefig(save_path)
    # print(f"✅ 合并图片已保存: {save_path}")
    plt.close(fig)

    model.train()


def calculate_kan_metrics1(model, device, noisy_data, clean_labels, batch_size=64, base=1, verbose=True):
    model.eval()
    all_preds = []

    # 统一转换为 Tensor
    if not isinstance(noisy_data, torch.Tensor):
        x_tensor = torch.from_numpy(noisy_data).float()
    else:
        x_tensor = noisy_data.float()

    dataset = TensorDataset(x_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch in loader:
            batch_x = batch[0].to(device)

            # --- [关键修复] 适配 EfficientKAN 的 2D 输入 ---
            # 如果数据是 3D (Batch, 1, Len)，压缩为 2D (Batch, Len)
            if batch_x.dim() == 3:
                batch_x = batch_x.squeeze(1)
            # 如果数据是 2D，保持不变；如果是一维，增加 batch 维
            elif batch_x.dim() == 1:
                batch_x = batch_x.unsqueeze(0)
            # ---------------------------------------------

            preds = model(batch_x)

            # 处理多返回值 (如 VMD 模式返回 tuple)
            if isinstance(preds, tuple):
                preds = preds[0]

            # 确保输出与标签维度一致 (Batch, Len)
            if preds.dim() == 3:
                preds = preds.squeeze(1)

            # 添加矫正系数
            preds = preds * base
            all_preds.append(preds.cpu().numpy())

    # 拼接结果
    all_preds = np.concatenate(all_preds, axis=0).squeeze()

    # 确保 clean_labels 也是 (Batch, Len)
    if isinstance(clean_labels, torch.Tensor):
        clean_labels = clean_labels.cpu().numpy()
    clean_labels = clean_labels.squeeze()

    # 防止单个样本时维度消失
    if all_preds.ndim == 1:
        all_preds = all_preds.reshape(1, -1)
        clean_labels = clean_labels.reshape(1, -1)

    # --- SNR 计算 ---
    # axis=1 表示沿着时间轴求和
    signal_power = np.sum(clean_labels ** 2, axis=1)
    residue_power = np.sum((clean_labels - all_preds) ** 2, axis=1)

    # 防止除零错误
    residue_power[residue_power == 0] = 1e-12
    snr_per_sample = 10 * np.log10(signal_power / residue_power)

    # 1. 全局平均 SNR (会被低浓度拉低)
    avg_snr_global = np.mean(snr_per_sample)

    # 2. 【关键优化】有效浓度区域 SNR
    # 计算每个样本的信号幅值 (Peak-to-Peak)
    amplitudes = np.max(clean_labels, axis=1) - np.min(clean_labels, axis=1)
    max_amp = np.max(amplitudes)

    # 设定阈值：只统计浓度大于 10% 满量程的样本
    threshold_amp = max_amp * 0.10
    valid_indices = np.where(amplitudes > threshold_amp)[0]

    if len(valid_indices) > 0:
        avg_snr_effective = np.mean(snr_per_sample[valid_indices])
    else:
        avg_snr_effective = 0.0

    # --- CV 计算 (稳定性指标) ---
    clean_p2p = np.max(clean_labels, axis=1) - np.min(clean_labels, axis=1)
    # 只看最高浓度那部分 (前 10% 的高浓度样本)
    high_conc_indices = np.where(clean_p2p > (np.max(clean_p2p) * 0.90))[0]

    if len(high_conc_indices) > 0:
        target_preds = all_preds[high_conc_indices]
        pred_p2p = np.max(target_preds, axis=1) - np.min(target_preds, axis=1)
        mu = np.mean(pred_p2p)
        sigma = np.std(pred_p2p, ddof=1)
        cv_permille = (sigma / mu) * 1000 if mu != 0 else float('inf')
    else:
        cv_permille = 0.0

    if verbose:
        # 打印格式优化
        print(f"Global SNR: {avg_snr_global:.2f}dB | Effective SNR: {avg_snr_effective:.2f}dB | CV: {cv_permille:.2f}‰")

    return avg_snr_effective, cv_permille


# 修改的竖状绘图 (包含维度修复)
def plot1(model, device, noisy_data, clean_data, sample_indices, save_dir="results_img_kan", global_cv=None, base=1):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 确保 sample_indices 是列表
    if isinstance(sample_indices, int):
        sample_indices = [sample_indices]

    # 过滤越界索引
    valid_indices = [i for i in sample_indices if i < len(noisy_data)]
    num_plots = len(valid_indices)

    if num_plots == 0:
        print("⚠️ 没有有效的索引，跳过绘图")
        return

    model.eval()
    plt.ioff()  # 关闭交互模式，后台绘图

    # 创建大画布
    fig, axes = plt.subplots(nrows=num_plots, ncols=1, figsize=(10, 4 * num_plots), dpi=120)

    if num_plots == 1:
        axes = [axes]

    with torch.no_grad():
        for ax, idx in zip(axes, valid_indices):

            # --- 1. 数据准备 ---
            noisy_sample = noisy_data[idx]
            clean_sample = clean_data[idx]

            # --- [关键修复] 维度调整 ---
            # 目标: (1, Length) = (1, 2000)
            if isinstance(noisy_sample, torch.Tensor):
                inp = noisy_sample.cpu().numpy()
            else:
                inp = noisy_sample

            # 强制 reshape 为 (1, Total_Points) 以适配 MLP 结构
            inp = inp.reshape(1, -1)

            tensor_in = torch.from_numpy(inp).float().to(device)

            # Inference
            pred = model(tensor_in)

            if isinstance(pred, tuple):
                pred = pred[0]

            # 矫正
            pred = pred * base

            # 转回 Numpy 绘图 (全部 squeeze 成 1维向量)
            pred_curve = pred.cpu().numpy().squeeze()
            clean_curve = clean_sample.squeeze()
            noisy_curve = inp.squeeze()

            # --- 2. 计算单样本 SNR ---
            signal_power = np.sum(clean_curve ** 2)
            noise_power = np.sum((clean_curve - pred_curve) ** 2)
            snr_val = 10 * np.log10(signal_power / noise_power) if noise_power != 0 else float('inf')

            # --- 3. 绘图 ---
            ax.plot(clean_curve, label="Clean (Label)", color='green', linewidth=1.5, alpha=0.9)
            ax.plot(noisy_curve, label="Input (Noisy)", color='lightgray', alpha=0.7, linewidth=0.8, zorder=0)
            ax.plot(pred_curve, label="Denoised (Pred)", color='red', linestyle='--', linewidth=1.2)

            title_str = f"Sample {idx}"
            metrics_str = f"SNR: {snr_val:.2f} dB"
            if global_cv is not None:
                metrics_str += f" | Global C.V.: {global_cv:.2f} ‰"

            ax.set_title(f"{title_str}\n{metrics_str}", fontsize=12)
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
            ax.set_ylabel("Amplitude")

    plt.xlabel("Time Points")
    plt.tight_layout()

    indices_str = "_".join(map(str, valid_indices))
    file_name = f"idx_{indices_str}.png"
    save_path = os.path.join(save_dir, file_name)

    plt.savefig(save_path)
    # print(f"✅ 图片已保存: {save_path}")
    plt.close(fig)

    model.train()
# === 5. 绘制 loss 曲线 ===
def plot_loss(
        train_loss,
        test_loss,
        title="Training & Test Loss",
        save_path=None,
        show=True
):
    """
    绘制 train / test loss 曲线

    Args:
        train_loss (list or np.ndarray)
        test_loss  (list or np.ndarray)
        title (str)
        save_path (str): 若不为 None，则保存图片
        show (bool): 是否显示
    """

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(8, 5), dpi=120)

    plt.plot(epochs, train_loss, label="Train Loss", linewidth=2)
    plt.plot(epochs, test_loss, label="Test Loss", linewidth=2)

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)
        print(f"✅ Loss 曲线已保存: {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

# 根据index画图，预测no_label
def plot_predict(
    model,
    device,
    noisy_data,
    sample_indices,
    save_dir="预测数据",
):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    if isinstance(sample_indices, int):
        sample_indices = [sample_indices]

    model.eval()
    plt.ioff()

    with torch.no_grad():
        for idx in sample_indices:
            if idx >= len(noisy_data):
                continue

            noisy_sample = noisy_data[idx]

            # 保证输入 shape = (1, 1, L)
            if noisy_sample.ndim == 1:
                inp = noisy_sample.reshape(1, 1, -1)
            else:
                inp = noisy_sample.reshape(1, 1, -1)

            tensor_in = torch.from_numpy(inp).float().to(device)

            # 模型预测
            pred = model(tensor_in)
            pred_curve = pred.cpu().numpy().squeeze()
            noisy_curve = noisy_sample.squeeze()

            # ====== 绘图 ======
            fig = plt.figure(figsize=(10, 6), dpi=120)

            plt.plot(
                noisy_curve,
                label="Input (Noisy)",
                color="lightgray",
                alpha=0.8,
                linewidth=1.0,
                zorder=0,
            )

            plt.plot(
                pred_curve,
                label="Denoised (Pred)",
                color="red",
                linestyle="--",
                linewidth=1.5,
            )

            plt.title(f"Sample {idx} Prediction Result", fontsize=12, pad=10)
            plt.legend(loc="upper right")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            file_name = f"{idx}_pred.png"
            save_path = os.path.join(save_dir, file_name)
            plt.savefig(save_path)
            print(f"✅ 图片已保存: {save_path}")

            plt.close(fig)

    model.train()

#test数据画图
def plot_test(data_dir, conc_list, file_prefix='clean', save_path=None):
    """
    根据浓度列表读取 .npy 文件并绘制波形对比图。

    参数:
    data_dir    (str): .npy 文件所在的文件夹路径 (例如 'test_npy')
    conc_list   (list): 需要绘制的浓度列表 (数字列表)
    file_prefix (str): 文件名前缀，默认为 'clean' (也可以是 'noisy' 或其他)
    save_path   (str): 如果不为 None，则将图片保存到该路径
    """"""
    读取每个浓度的 .npy 文件，计算所有样本的平均值，然后画出一条平均波形。
    """

    # --- 1. 设置绘图风格 ---
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.linewidth'] = 1.0

    plt.figure(figsize=(8, 6), dpi=120)

    # 颜色列表
    colors = ['blue', 'red', 'lime', 'cyan', 'gold', 'magenta', 'purple', 'black']

    file_found_count = 0

    for i, conc in enumerate(conc_list):
        file_name = f"{file_prefix}_{conc}.npy"
        file_path = os.path.join(data_dir, file_name)

        if os.path.exists(file_path):
            try:
                # 1. 读取数据 (假设形状是 [样本数, 2000])
                data = np.load(file_path)
                # 2. 【核心修改】计算平均值
                # axis=0 表示沿着“行”也就是样本维度取平均，把 N 条变成 1 条
                if data.ndim > 1:
                    data_avg = np.mean(data, axis=0)
                    data_avg -=data[0][0]
                else:
                    data_avg = data # 如果本身就是1维数据，直接用

                # 3. 绘制这一条平均波形
                plt.plot(data_avg,
                         linewidth=1.5,
                         color=colors[i % len(colors)],
                         label=f"{conc} ppm·m")

                file_found_count += 1
                print(f"成功绘制: {file_name} (原始形状: {data.shape})")

            except Exception as e:
                print(f"读取或处理出错: {file_name}, {e}")
        else:
            print(f"跳过: 找不到文件 {file_path}")

    # --- 4. 装饰图表 ---
    if file_found_count > 0:
        plt.xlabel("Samples", fontsize=14, fontweight='bold')
        plt.ylabel("Amplitude (a.u.)", fontsize=14, fontweight='bold')
        plt.xlim(0, 2000)
        plt.grid(True, linestyle='-', alpha=0.3)

        # 图例去重：虽然现在逻辑对了不会重复，但保持好习惯
        plt.legend(loc='upper right', frameon=True, edgecolor='black', fancybox=False)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.show()
    else:
        print("未找到有效文件。")

from scipy.signal import savgol_filter
def refine_output_with_wavelet(data, wavelet='db8', level=5, mode='soft', threshold_factor=0.1):
    """
    对数据进行小波软阈值平滑 (兼容 Tensor 和 Numpy)
    接口与 refine_output_with_sg 完全一致，可直接替换。
    Args:
        data            : 模型输出, 可以是 Tensor 或 Numpy 数组
        wavelet         : 小波基，推荐 'db8' 或 'sym8'
        level           : 分解层数，推荐 4~6
        mode            : 阈值模式 'soft' 或 'hard'
        threshold_factor: 阈值系数，越小越保守，推荐 0.05~0.2
    Returns:
        refined_tensor  : 滤波后的 Tensor (保持与输入相同的设备)
    """
    import pywt

    # 1. 自动判断输入类型并转为 Numpy
    if isinstance(data, torch.Tensor):
        device = data.device
        signals_np = data.detach().cpu().numpy()
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        signals_np = data

    original_shape = signals_np.shape

    # 2. 统一reshape成 (N, L) 方便批量处理
    if signals_np.ndim == 3:
        N, C, L = signals_np.shape
        signals_np = signals_np.reshape(N * C, L)
        need_reshape = True
    elif signals_np.ndim == 2:
        need_reshape = False
    else:
        signals_np = signals_np[None, :]
        need_reshape = False

    # 3. 逐条做小波阈值处理
    filtered_list = []
    for sig in signals_np:
        coeffs = pywt.wavedec(sig, wavelet, level=level)
        # MAD估计噪声标准差（只用最细节层）
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = threshold_factor * sigma * np.sqrt(2 * np.log(len(sig) + 1e-8))
        # 近似系数不动，只对细节系数做阈值
        coeffs_thresh = [coeffs[0]] + [
            pywt.threshold(c, threshold, mode=mode) for c in coeffs[1:]
        ]
        reconstructed = pywt.waverec(coeffs_thresh, wavelet)[:len(sig)]
        filtered_list.append(reconstructed.astype(np.float32))

    filtered_np = np.stack(filtered_list, axis=0)

    # 4. 恢复原始shape
    if need_reshape:
        filtered_np = filtered_np.reshape(original_shape)

    # 5. 转回 Tensor 并放回原设备
    refined_tensor = torch.from_numpy(filtered_np).float().to(device)
    return refined_tensor

def refine_output_with_sg(data, window_length=31, polyorder=3):
    """
    对数据进行 Savitzky-Golay 平滑滤波 (兼容 Tensor 和 Numpy)
    Args:
        data: 模型输出, 可以是 Tensor 或 Numpy 数组
        window_length: 窗口长度
        polyorder: 多项式阶数
    Returns:
        refined_tensor: 滤波后的 Tensor (保持与输入相同的设备)
    """
    # 1. 自动判断输入类型并转为 Numpy
    if isinstance(data, torch.Tensor):
        # 如果是 Tensor，记录设备信息，并转为 Numpy
        device = data.device
        signals_np = data.detach().cpu().numpy()
    else:
        # 如果已经是 Numpy，直接使用
        # 默认转回 Tensor 时放在 CPU，或者你可以根据需要指定 device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        signals_np = data

    # 2. 应用 S-G 滤波
    # axis=-1 确保沿着最后一个维度 (序列长度) 滤波
    filtered_np = savgol_filter(signals_np, window_length=window_length, polyorder=polyorder, axis=-1, mode='interp')

    # 3. 统一转回 Tensor 并放回原来的设备
    # 这样下游代码无论是调 .cpu() 还是直接用，都不会报错
    refined_tensor = torch.from_numpy(filtered_np).float().to(device)

    return refined_tensor