# model_cnn.py (优化版)
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from music_dataset import MusicGenreDataset
from utils import evaluate_model
from sklearn.model_selection import KFold
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Windows 支持交互后端

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -------------------------
# 超参数
# -------------------------
LR = 1e-3  # 恢复学习率
NUM_EPOCHS = 50
BATCH_SIZE = 16
DROPOUT = 0.5  # 降低 Dropout
NUM_WORKERS = 0
SAVE_PATH = r"E:\train_output\cnn_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHT_DECAY = 1e-4  # 降低 L2 正则
EARLY_STOP_PATIENCE = 10  # 恢复耐心
IMPROVE_THRESHOLD_LOSS = 1e-4
IMPROVE_THRESHOLD_ACC = 0.005
USE_KFOLD = True
K_FOLDS = 5

# -------------------------
# 读取 label_dict
# -------------------------
def load_label_dict(mapping_txt):
    label_dict = {}
    with open(mapping_txt, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx, name = line.split(",", 1)
            label_dict[name] = int(idx)
    return label_dict

# -------------------------
# CNN 模型
# -------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, 1, 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.downsample = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else None

    def forward(self, x):
        residual = x
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        if self.downsample:
            residual = self.downsample(residual)
        x += residual
        return self.relu(x)

class MusicGenreCNN(nn.Module):
    def __init__(self, num_classes, input_shape, dropout=DROPOUT):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            ResidualBlock(32, 64),
            nn.MaxPool2d(2, 2),
            ResidualBlock(64, 128),
            nn.MaxPool2d(2, 2),
            ResidualBlock(128, 256),
            nn.MaxPool2d(2, 2)
        )

        with torch.no_grad():
            dummy = torch.zeros(1, *input_shape)
            out = self.conv(dummy)
            self.flatten_dim = out.view(1, -1).size(1)

        self.fc = nn.Sequential(
            nn.Linear(self.flatten_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# -------------------------
# 训练函数
# -------------------------
def train(train_csv, val_csv=None, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
          save_path=SAVE_PATH, num_workers=NUM_WORKERS, use_kfold=USE_KFOLD):
    label_dict = load_label_dict(r"E:\train_output\mel_features\label_mapping.txt")

    if use_kfold and val_csv is None:
        dataset = MusicGenreDataset(train_csv, augment=True)
        kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
        fold_results = []
        best_val_acc = 0.0
        best_model_state = None
        best_fold = 0
        best_epoch = 0

        for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
            print(f"\n=== 第 {fold+1}/{K_FOLDS} 折 ===")
            train_sub = torch.utils.data.Subset(dataset, train_idx)
            val_sub = torch.utils.data.Subset(MusicGenreDataset(train_csv, augment=False), val_idx)
            
            train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True, num_workers=num_workers)
            val_loader = DataLoader(val_sub, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            
            sample_x, _ = train_sub[0]
            input_shape = sample_x.shape
            num_classes = max([dataset.data[i][1] for i in train_idx]) + 1
            
            model, best_model_state, best_val_acc_fold, best_epoch_fold, metrics = _train_one_fold(train_loader, val_loader, num_classes, input_shape, num_epochs, lr)
            
            f1, roc = evaluate_model(model, val_loader, DEVICE, num_classes)
            print(f"第 {fold+1} 折 F1: {f1:.4f}, ROC-AUC: {roc:.4f}, 最佳轮次: {best_epoch_fold}")
            fold_results.append((f1, roc))
            
            if best_val_acc_fold > best_val_acc:
                best_val_acc = best_val_acc_fold
                best_model_state = model.state_dict()
                best_fold = fold + 1
                best_epoch = best_epoch_fold

        avg_f1 = np.mean([r[0] for r in fold_results])
        avg_roc = np.mean([r[1] for r in fold_results])
        print(f"\n平均 F1: {avg_f1:.4f}, 平均 ROC-AUC: {avg_roc:.4f}")
        print(f"保存最佳模型：第 {best_fold} 折，第 {best_epoch} 轮，验证准确率: {best_val_acc:.4f}")
        
        torch.save({
            "model_state_dict": best_model_state,
            "input_shape": input_shape,
            "num_classes": num_classes,
            "label_dict": {v: k for k, v in label_dict.items()}
        }, save_path)
        print(f"最佳模型保存到 {save_path}")
    
    else:
        train_ds = MusicGenreDataset(train_csv, augment=True)
        val_loader = None
        if val_csv:
            val_ds = MusicGenreDataset(val_csv, augment=False)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
            print(f"验证集加载完成，共 {len(val_ds)} 条样本")

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        sample_x, _ = train_ds[0]
        input_shape = sample_x.shape
        num_classes = max([t[1] for t in train_ds.data]) + 1

        print(f"样本输入形状: {input_shape}，类别数: {num_classes}，训练样本数: {len(train_ds)}")

        model, best_model_state, best_val_acc, best_epoch, (train_losses, val_losses, train_accs, val_accs) = _train_one_fold(train_loader, val_loader, num_classes, input_shape, num_epochs, lr)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.plot(train_losses, 'r-', label='训练损失')
        if val_losses: ax1.plot(val_losses, 'b-', label='验证损失')
        ax1.set_title('损失变化曲线'); ax1.legend()

        ax2.plot(train_accs, 'r-', label='训练准确率')
        if val_accs: ax2.plot(val_accs, 'b-', label='验证准确率')
        ax2.set_title('准确率变化曲线'); ax2.legend()

        plt.show()
        
        print(f"保存最佳模型：第 {best_epoch} 轮，验证准确率: {best_val_acc:.4f}")
        torch.save({
            "model_state_dict": best_model_state,
            "input_shape": input_shape,
            "num_classes": num_classes,
            "label_dict": {v: k for k, v in label_dict.items()}
        }, save_path)
        print(f"最佳模型保存到 {save_path}")
        
        if val_loader:
            f1, roc = evaluate_model(model, val_loader, DEVICE, num_classes)
            print(f"F1: {f1:.4f}, ROC-AUC: {roc:.4f}")

def _train_one_fold(train_loader, val_loader, num_classes, input_shape, num_epochs, lr):
    model = MusicGenreCNN(num_classes=num_classes, input_shape=input_shape).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)  # 更平滑调度

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_model_state = None
    best_epoch = 0
    no_improve_rounds = 0

    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    for epoch in range(1, num_epochs + 1):
        model.train()
        train_loss, correct, total = 0, 0, 0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(xb)
            loss = criterion(outputs, yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * xb.size(0)
            correct += (outputs.argmax(1) == yb).sum().item()
            total += xb.size(0)

        train_loss /= total
        train_acc = correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        if val_loader:
            model.eval()
            val_loss, val_correct, val_total = 0, 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    outputs = model(xb)
                    loss = criterion(outputs, yb)
                    val_loss += loss.item() * xb.size(0)
                    val_correct += (outputs.argmax(1) == yb).sum().item()
                    val_total += xb.size(0)

            val_loss /= val_total
            val_acc = val_correct / val_total
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            scheduler.step()

            print(f"第 {epoch:02d}/{num_epochs} 轮 | "
                  f"训练损失: {train_loss:.4f}，训练准确率: {train_acc:.4f} | "
                  f"验证损失: {val_loss:.4f}，验证准确率: {val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_val_loss = val_loss
                best_model_state = model.state_dict()
                best_epoch = epoch
                no_improve_rounds = 0
            else:
                no_improve_rounds += 1

            if no_improve_rounds >= EARLY_STOP_PATIENCE:
                print(f"验证集连续 {EARLY_STOP_PATIENCE} 轮无明显提升，提前结束训练。")
                break

    return model, best_model_state, best_val_acc, best_epoch, (train_losses, val_losses, train_accs, val_accs)

if __name__ == "__main__":
    train_csv = r"E:\train_output\mel_features\train.csv"
    val_csv = r"E:\train_output\mel_features\val.csv"
    train(train_csv, val_csv=val_csv)