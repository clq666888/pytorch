# music_dataset.py （支持 .npy 文件）
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from utils import get_augmentations

class MusicGenreDataset(Dataset):
    def __init__(self, csv_file, augment=False):
        self.data = pd.read_csv(csv_file).values.tolist()
        self.augment = augment
        self.aug = get_augmentations() if augment else None

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path, label = self.data[idx]
        path = path.replace("\\", "/")

        # 直接加载 .npy 文件
        mel = np.load(path)  # [n_mels, time]
        mel = torch.FloatTensor(mel).unsqueeze(0)  # [1, n_mels, time]

        # 标准化
        mean = mel.mean()
        std = mel.std()
        mel = (mel - mean) / (std + 1e-6)

        # 增强
        if self.aug:
            mel = self.aug(mel)

        return mel, int(label)