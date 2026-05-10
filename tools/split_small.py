import os

import numpy as np


def downsample_every_k(train_path, label_path, k=5):
    """
    每 k 个样本取 1 个（train / label 同步）

    Returns:
        train_small, label_small
    """
    train = np.load(train_path)
    label = np.load(label_path)

    assert len(train) == len(label), "❌ train 和 label 数量不一致"

    # 核心：切片
    train_small = train[::k]
    label_small = label[::k]

    print("原始 train:", train.shape)
    print("下采样 train:", train_small.shape)


    return train_small, label_small

if __name__ == '__main__':

    print(os.getcwd())

    train_small, label_small = downsample_every_k(
        train_path="../data_npy/train_total.npy",
        label_path="../data_npy/label_total.npy",
        k=5
    )

    np.save("../data_npy/train_small.npy", train_small)
    np.save("../data_npy/test_small.npy", label_small)