# @Time    : 2026/01/08 (Optimized for High SNR)
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from matplotlib import pyplot as plt
import torch
from torch import nn
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm

from models.train_model import Filter3_1
from tools.tools import (
    build_dataloader,
    calculate_kan_metrics,
    plot,
    plot_loss,
    split_train_test,
)

plt.ion()

def training_3(
    model,
    train_loader,
    test_loader,
    device,
    optimizer,
    criterion,
    epochs,
    adjust=False,
    checkpoint_path="test_model.pth",
):
    model.to(device)

    train_loss_history = []
    test_loss_history = []

    if checkpoint_path:
        checkpoint_dir = os.path.dirname(checkpoint_path)
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)

    scheduler = (
        lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )
        if adjust else None
    )

    for e in range(epochs):
        # =======================
        # 1️⃣ Training
        # =======================
        model.train()
        epoch_train_loss_sum = 0.0

        pbar = tqdm(
            total=len(train_loader.dataset),
            unit="sample",
            ncols=100,
            desc=f"Epoch {e + 1}/{epochs}"
        )

        for batch_idx, (batch_x, batch_y) in enumerate(train_loader):
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            prediction = model(batch_x)
            loss = criterion(prediction, batch_y)

            epoch_train_loss_sum += loss.item()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_avg_loss = epoch_train_loss_sum / (batch_idx + 1)

            pbar.update(batch_x.size(0))
            pbar.set_postfix(train_loss=f"{running_avg_loss:.11f}")

        pbar.close()

        avg_train_loss = epoch_train_loss_sum / len(train_loader)
        train_loss_history.append(avg_train_loss)

        # =======================
        # 2️⃣ Validation / Test
        # =======================
        model.eval()
        epoch_test_loss_sum = 0.0

        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                prediction = model(batch_x)
                loss = criterion(prediction, batch_y)

                epoch_test_loss_sum += loss.item()

        avg_test_loss = epoch_test_loss_sum / len(test_loader)
        test_loss_history.append(avg_test_loss)

        # =======================
        # 3️⃣ Logging
        # =======================
        print(
            f"📉 Epoch {e + 1}: "
            f"Train={avg_train_loss:.10f} | "
            f"Test={avg_test_loss:.10f}"
        )

        # 保存最新模型（可改为 best）
        if checkpoint_path:
            torch.save(model.state_dict(), checkpoint_path)

        if scheduler:
            scheduler.step()

    return train_loss_history, test_loss_history

# ================= 主程序 =================
if __name__ == "__main__":
    #存储常量
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_PATH = 'data_npy/train_total.npy'
    LABEL_PATH = 'data_npy/label_total.npy'
    OUTPUT_DIR = 'outputs'
    CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, 'filter3_1_latest.pth')
    PLOT_DIR = os.path.join(OUTPUT_DIR, 'plots')
    LOSS_FIGURE_PATH = os.path.join(OUTPUT_DIR, 'loss.png')
    NUM_WORKERS = 8
    BATCH_SIZE = 64
    EPOCHS = 100
    PLOT_INDEX = [6]

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # criterion = MaskedMSELoss().to(DEVICE)
    criterion = nn.MSELoss().to(DEVICE)
    model = Filter3_1().to(DEVICE)  # 模型加载到GPU上
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("Loading data...")
    X_train, y_train, X_test, y_test = split_train_test(DATA_PATH, LABEL_PATH)
    train_loader, test_loader = build_dataloader(
        X_train, y_train, X_test, y_test, batch_size=BATCH_SIZE, num_workers=0
    )

    train_loss, test_loss = training_3(
        model,
        train_loader,
        test_loader,
        DEVICE,
        optimizer,
        criterion,
        epochs=EPOCHS,
        adjust=True,
        checkpoint_path=CHECKPOINT_PATH,
    )
    print("Training Completed. Evaluating metrics...")

    # 计算指标 (查看 Effective SNR)
    avg_snr, cv_val = calculate_kan_metrics(model, DEVICE, X_test, y_test)

    # 画图
    plot(model, DEVICE, X_test, y_test, PLOT_INDEX, save_dir=PLOT_DIR, global_cv=cv_val)
    plot_loss(train_loss, test_loss, save_path=LOSS_FIGURE_PATH)
