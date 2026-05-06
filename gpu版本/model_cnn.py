# model_cnn.py （完整版：加训练曲线图 + 混淆矩阵已通过 utils 调用）
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import pandas as pd
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from utils import get_augmentations, mixup_data, evaluate_model, FocalLoss
import matplotlib.pyplot as plt  # 新增导入

# ========================= 超参数（中文注释） =========================
LR = 1e-4                    # 初始学习率：1e-4 收敛稳定
NUM_EPOCHS = 100             # 最大训练轮数：100 轮足够收敛
BATCH_SIZE = 32              # 批次大小：32 适配 GTX 1660 显存
DROPOUT = 0.5                # Dropout 率：0.5 防止过拟合
SAVE_PATH = r"E:\train_output\gpu_model\final_model.pth"  # 模型保存路径
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择 GPU
EARLY_STOP_PATIENCE = 15     # 早停耐心：15 轮不提升就停止
USE_MIXUP = True             # 是否启用 Mixup 数据增强
MIXUP_ALPHA = 0.2            # Mixup 强度：Beta(0.2, 0.2)
USE_SPEC_AUG = True          # 是否启用 SpecAugment 频谱增强
USE_FOCAL = True             # 是否启用 Focal Loss 解决类别不平衡
USE_FP16 = True              # 是否启用混合精度训练（加速 + 省显存）
# =================================================================

# ------------------------ ECA 注意力模块 ------------------------
class ECA(nn.Module):
    def __init__(self, c, k=3):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, k, padding=(k-1)//2, bias=False)
        self.sig = nn.Sigmoid()
    def forward(self, x):
        y = self.avg(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        return x * self.sig(y)

# ------------------------ 残差块（带 ECA） ------------------------
class ResBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, 1, 1)
        self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1)
        self.b2 = nn.BatchNorm2d(o)
        self.e = ECA(o)
        self.r = nn.ReLU()
        self.d = nn.Conv2d(i, o, 1) if i != o else None
    def forward(self, x):
        r = x
        x = self.r(self.b1(self.c1(x)))
        x = self.b2(self.c2(x))
        x = self.e(x)
        if self.d: r = self.d(r)
        return self.r(x + r)

# ------------------------ 主模型 ------------------------
class MusicCNN(nn.Module):
    def __init__(self, num_classes, input_shape):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            ResBlock(32, 64), nn.MaxPool2d(2),
            ResBlock(64, 128), nn.MaxPool2d(2),
            ResBlock(128, 256), nn.MaxPool2d(2),
            ResBlock(256, 512), nn.AdaptiveAvgPool2d(1)
        )
        with torch.no_grad():
            self.fc_dim = self.conv(torch.zeros(1, *input_shape)).view(1, -1).size(1)
        self.fc = nn.Sequential(
            nn.Linear(self.fc_dim, 512), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(256, num_classes)
        )
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ------------------------ 数据集 ------------------------
class MusicDataset(Dataset):
    def __init__(self, csv, aug=False):
        self.data = pd.read_csv(csv).values.tolist()
        self.aug = get_augmentations() if aug else None
    def __len__(self): return len(self.data)
    def __getitem__(self, i):
        path, label = self.data[i]
        mel = np.load(path.replace("\\", "/"))
        mel = torch.FloatTensor(mel).unsqueeze(0)
        mel = (mel - mel.mean()) / (mel.std() + 1e-6)
        if self.aug: mel = self.aug(mel)
        return mel, int(label)

# ------------------------ 训练主函数 ------------------------
def train(train_csv, val_csv):
    train_ds = MusicDataset(train_csv, USE_SPEC_AUG)
    val_ds = MusicDataset(val_csv, False)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, pin_memory=True)

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    x0, _ = train_ds[0]
    model = MusicCNN(len(set([y for _, y in train_ds.data])), x0.shape).to(DEVICE)
    labels = [y for _, y in train_ds]
    w = compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    criterion = FocalLoss() if USE_FOCAL else nn.CrossEntropyLoss(weight=torch.tensor(w).to(DEVICE))
    opt = optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler() if USE_FP16 and DEVICE.type == 'cuda' else None

    best_acc = 0.0
    patience = 0
    best_epoch = 0

    # 新增：收集曲线数据
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        train_loss = train_correct = train_total = 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if USE_MIXUP:
                x, ya, yb, lam = mixup_data(x, y, MIXUP_ALPHA)
            else:
                ya, yb, lam = y, y, 1.0
            opt.zero_grad()
            if USE_FP16 and DEVICE.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    out = model(x)
                    loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                out = model(x)
                loss = lam * criterion(out, ya) + (1 - lam) * criterion(out, yb)
                loss.backward()
                opt.step()
            train_loss += loss.item()
            pred = out.argmax(1)
            train_correct += (lam * (pred == ya) + (1 - lam) * (pred == yb)).sum().item()
            train_total += y.size(0)

        # 验证
        model.eval()
        val_loss = val_correct = val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                val_loss += loss.item()
                val_correct += (out.argmax(1) == y).sum().item()
                val_total += y.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total

        # 收集数据
        train_losses.append(train_loss / len(train_loader))
        val_losses.append(val_loss / len(val_loader))
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        # 【原输出格式 100% 保留，只改中文为英文】
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss/len(train_loader):.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss/len(val_loader):.4f}, Val Acc: {val_acc:.4f}")

        # 保存全局最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            patience = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "input_shape": x0.shape,
                "num_classes": len(set([y for _, y in train_ds.data]))
            }, SAVE_PATH)
        else:
            patience += 1

        # 早停 + 画图
        if patience >= EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch}")
            print(f"Best model saved from epoch {best_epoch} (Val Acc: {best_acc:.4f})")

            # 绘制训练曲线图（标题英文）
            epochs = range(1, len(train_losses) + 1)
            plt.figure(figsize=(12, 5))

            plt.subplot(1, 2, 1)
            plt.plot(epochs, train_losses, 'r-', label='Train Loss')
            plt.plot(epochs, val_losses, 'b-', label='Val Loss')
            plt.title('Loss Curve')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()

            plt.subplot(1, 2, 2)
            plt.plot(epochs, train_accs, 'r-', label='Train Acc')
            plt.plot(epochs, val_accs, 'b-', label='Val Acc')
            plt.title('Accuracy Curve')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()

            plt.tight_layout()
            plt.show()

            break

    # 最终评估
    f1, auc = evaluate_model(model, val_loader, DEVICE)
    print(f"Training completed! F1: {f1:.4f}, ROC-AUC: {auc:.4f}")

if __name__ == "__main__":
    train(r"E:\train_output\mel_features\train.csv", r"E:\train_output\mel_features\val.csv")