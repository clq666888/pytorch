# utils.py (优化版)
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import torchaudio.transforms as T

# 自定义翻转模块
class Flip(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if np.random.rand() > 0.5:
            return torch.flip(x, dims=[-1])
        return x

# 数据增强变换（增强 SpecAugment）
def get_augmentations():
    return nn.Sequential(
        Flip(),
        T.SpecAugment(
            time_mask_param=80,
            freq_mask_param=20,
            n_time_masks=2,  # 增加时间掩码
            n_freq_masks=2   # 增加频率掩码
        )
    )

# 评估函数
def evaluate_model(model, loader, device, num_classes):
    model.eval()
    y_true, y_pred, y_probs = [], [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            outputs = model(xb)
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            preds = outputs.argmax(1).cpu().numpy()
            y_true.extend(yb.cpu().numpy())
            y_pred.extend(preds)
            y_probs.extend(probs)
    
    cm = confusion_matrix(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    if num_classes == 2:
        roc = roc_auc_score(y_true, np.array(y_probs)[:,1])
    else:
        roc = roc_auc_score(y_true, y_probs, multi_class='ovr')
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('混淆矩阵')
    plt.xlabel('预测')
    plt.ylabel('真实')
    plt.show()
    
    return f1, roc