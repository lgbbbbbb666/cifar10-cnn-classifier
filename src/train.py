# -*- coding: utf-8 -*-
"""CIFAR-10 图像分类（CNN）

在原项目（LeNet 风格的小 CNN）基础上做了这些完善：
1. 修复原脚本的 bug：缺少 `import torch`、训练循环里多余的 `break`（只训练一个 batch）
2. 加入 GPU 训练、数据增强（RandomCrop + RandomHorizontalFlip + Normalize）
3. 每个 epoch 在测试集上评估，保存最佳模型
4. 输出训练曲线、样例预测图、metrics.json

运行：
    python src/train.py --epochs 20
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

CLASSES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def create_dataset():
    """返回 (train_dataset, test_dataset)。数据自动下载到项目 data/ 下。"""
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    train_dataset = datasets.CIFAR10(root=str(DATA_DIR), train=True,
                                     download=True, transform=train_transform)
    test_dataset = datasets.CIFAR10(root=str(DATA_DIR), train=False,
                                    download=True, transform=test_transform)
    return train_dataset, test_dataset


class ImageModel(nn.Module):
    """原项目的 CNN 结构：conv1 -> pool -> conv2 -> pool -> fc120 -> fc84 -> fc10"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 3, stride=1)
        self.pool1 = nn.MaxPool2d(2, 2, 0)
        self.conv2 = nn.Conv2d(6, 16, 3, stride=1)
        self.pool2 = nn.MaxPool2d(2, 2, 0)
        self.linear1 = nn.Linear(576, 120)
        self.linear2 = nn.Linear(120, 84)
        self.output = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = x.reshape(x.size(0), -1)
        x = torch.relu(self.linear1(x))
        x = torch.relu(self.linear2(x))
        return self.output(x)


def evaluate(model, dataloader, device):
    """返回 (平均 loss, 准确率)。"""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total_loss += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    return total_loss / total, correct / total


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, history["train_loss"], label="训练集")
    axes[0].plot(epochs, history["test_loss"], label="测试集")
    axes[0].set_title("Loss 曲线")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="训练集")
    axes[1].plot(epochs, history["test_acc"], label="测试集")
    axes[1].set_title("Accuracy 曲线")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_predictions(model, test_dataset, device, path, num=16):
    """随机抽 16 张测试图，画图并标出真实/预测类别。"""
    model.eval()
    raw_images = test_dataset.data                    # (N, 32, 32, 3) uint8
    labels = np.array(test_dataset.targets)
    rng = np.random.default_rng(42)
    idxs = rng.choice(len(test_dataset), num, replace=False)

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    imgs = torch.stack([transform(raw_images[i]) for i in idxs]).to(device)
    with torch.no_grad():
        preds = model(imgs).argmax(dim=1).cpu().numpy()

    cols, rows = 4, int(np.ceil(num / 4))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.6))
    for ax, i, pred in zip(axes.ravel(), idxs, preds):
        ax.imshow(raw_images[i])
        ok = "√" if pred == labels[i] else "×"
        ax.set_title(f"真实:{CLASSES[labels[i]]} 预测:{CLASSES[pred]} {ok}", fontsize=9)
        ax.axis("off")
    fig.suptitle("CIFAR-10 测试集预测样例")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("设备：", device)

    train_dataset, test_dataset = create_dataset()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    print(f"训练集 {len(train_dataset)} 张，测试集 {len(test_dataset)} 张")

    model = ImageModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_acc = 0.0

    for epoch in range(args.epochs):
        model.train()
        start_time = time.time()
        total_loss, correct, total = 0.0, 0, 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)

        scheduler.step()
        train_loss, train_acc = total_loss / total, correct / total
        test_loss, test_acc = evaluate(model, test_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), MODELS_DIR / "cifar10_cnn.pth")

        print(f"Epoch {epoch + 1:2d}/{args.epochs} | train_loss {train_loss:.4f} "
              f"train_acc {train_acc:.4f} | test_loss {test_loss:.4f} "
              f"test_acc {test_acc:.4f} | {time.time() - start_time:.1f}s")

    # 用最佳模型做最终测试
    model.load_state_dict(torch.load(MODELS_DIR / "cifar10_cnn.pth", map_location=device))
    final_loss, final_acc = evaluate(model, test_loader, device)

    (RESULTS_DIR / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8")
    metrics = {
        "dataset": "CIFAR-10 (50000 train / 10000 test)",
        "model": "LeNet-style CNN (conv1 3->6, conv2 6->16, fc 576->120->84->10)",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "best_test_accuracy": round(float(best_acc), 4),
        "final_test_accuracy": round(float(final_acc), 4),
        "final_test_loss": round(float(final_loss), 4),
    }
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_curves(history, RESULTS_DIR / "training_curves.png")
    plot_predictions(model, test_dataset, device, RESULTS_DIR / "sample_predictions.png")
    print(f"最佳测试准确率：{best_acc:.4f}；结果已保存到 {RESULTS_DIR}")


if __name__ == "__main__":
    main()
