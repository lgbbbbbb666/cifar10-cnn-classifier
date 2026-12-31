# CIFAR-10 图像分类（CNN · PyTorch）

用一个小型 LeNet 风格 CNN 在 CIFAR-10（10 类彩色图片，50000 训练 / 10000 测试）上做图像分类：
支持 GPU、数据增强、余弦退火学习率、每轮评估保存最佳模型，并输出训练曲线和预测样例图。

## 结果

| 项 | 值 |
|---|---|
| 模型 | Conv(3→6,3×3) → Pool → Conv(6→16,3×3) → Pool → FC(576→120→84→10) |
| 参数量 | 约 8.1 万 |
| 训练 | 20 epochs，batch 128，Adam lr=1e-3 + CosineAnnealingLR，RTX 5060 约 17s/epoch（约 6 分钟） |
| 最佳测试集准确率 | **66.20%**（epoch 20） |
| 最终测试 loss | 0.9691 |

![训练曲线](results/training_curves.png)

![预测样例](results/sample_predictions.png)

> 说明：这个 LeNet 版小网络只有 6/16 两个卷积通道、没有 BatchNorm，20 轮能到 ~66% 属于正常水平（人类约 94%）。
> 想再往上冲可以：加宽通道（32→64→128）、加 BatchNorm、用 ResNet 或预训练模型，或把训练轮数加到 50+。

## 目录结构

```
cifar10-cnn-classifier/
├── src/train.py              # 训练、评估、画曲线、画预测样例
├── data/                     # 自动下载 CIFAR-10（已 .gitignore，不入库）
├── models/cifar10_cnn.pth    # 最佳模型权重（已 .gitignore）
├── results/
│   ├── history.json          # 每轮 loss / acc
│   ├── metrics.json          # 最终指标
│   ├── training_curves.png
│   └── sample_predictions.png
├── requirements.txt
└── README.md
```

## 运行

```bash
pip install -r requirements.txt
python src/train.py --epochs 20
```

首次运行会自动下载 CIFAR-10 到 `data/`（约 170MB）。可用参数：`--epochs`、`--batch-size`、`--lr`、`--seed`。

## 原版 → 完善版改了什么

原项目 `图像分类.py` 直接运行会报错 / 学不到东西，主要修了：

| 原版问题 | 修复 |
|---|---|
| 缺 `import torch`，运行直接 NameError | 补全导入 |
| 训练循环里有 `break`，每个 epoch 只训练 1 个 batch | 删除 `break`，完整遍历训练集 |
| 只能 CPU，速度慢 | 自动检测 CUDA，RTX 5060 上 17s/epoch |
| 没有测试集评估、没有保存模型 | 每轮评估测试集，保存最佳权重到 `models/` |
| 无数据增强、无学习率调度 | 加 RandomCrop + RandomHorizontalFlip + Normalize，CosineAnnealingLR |
| 无任何输出文件 | 输出 `history.json`、`metrics.json`、训练曲线和 16 张预测样例图 |
| 硬编码路径 | 基于 `Path(__file__)` 定位项目目录，任意目录都能跑 |
