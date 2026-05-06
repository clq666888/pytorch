# music_dataset.py (确认版)
import torch
from torch.utils.data import Dataset
import numpy as np
import csv
from utils import get_augmentations  # 从 utils.py 导入增强函数

class MusicGenreDataset(Dataset):
    def __init__(self, csv_file, augment=False):
        # csv_file: csv文件路径，第一列为npy特征路径，第二列为标签
        # augment: 是否应用数据增强（仅训练时设True）
        self.data = []
        self.augment = augment
        self.transform = get_augmentations() if augment else None

        # 读取 CSV
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader)  # 跳过表头
            for row in reader:
                self.data.append((row[0], int(row[1])))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        feature_path, label = self.data[idx]
        feat = np.load(feature_path)  # [H, W] e.g. [148, 1292]
        
        # 增加通道维度 [1, H, W]
        feat = np.expand_dims(feat, axis=0)

        feat_tensor = torch.tensor(feat, dtype=torch.float32)
        
        # 应用增强（如果启用，只在训练时）
        if self.transform:
            feat_tensor = self.transform(feat_tensor)

        label_tensor = torch.tensor(label, dtype=torch.long)

        return feat_tensor, label_tensor

# --------------------------
# 测试代码（运行这个验证）
# --------------------------
if __name__ == "__main__":
    csv_path = r"E:\train_output\mel_features\train.csv"
    dataset = MusicGenreDataset(csv_path, augment=True)
    
    # 测试 DataLoader
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)

    for xb, yb in loader:
        print("特征形状:", xb.shape)  # 应为 (4, 1, 148, 1292) 或类似
        print("每个batch特征最大值:", xb.max().item(), "最小值:", xb.min().item())
        print("标签:", yb)
        break