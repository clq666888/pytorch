# predict.py (修复版)
import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as nnf
import librosa
import numpy as np
from model_cnn import MusicGenreCNN

# ====== 配置：按需修改 ======
MODEL_PATH = r"E:\train_output\cnn_model.pth"
LABEL_MAP_PATH = r"E:\train_output\mel_features\label_mapping.txt"
AUDIO_PATH = r"E:\train_output\music_test\test.mp3"
TARGET_WIDTH = 1292  # 与 extract_features.py 一致
N_MFCC = 20          # 与 extract_features.py 一致
# ===========================

# 1) 载入 checkpoint
print("载入 checkpoint:", MODEL_PATH)
checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
num_classes_ck = checkpoint.get("num_classes")
input_shape = checkpoint.get("input_shape")
label_dict_from_ck = checkpoint.get("label_dict", None)
print("Checkpoint input_shape:", input_shape)

# 2) 读取 label_map
inv_label = label_dict_from_ck or {}
if not inv_label and os.path.exists(LABEL_MAP_PATH):
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            idx_str, name = line.split(",", 1)
            inv_label[int(idx_str)] = name
if not inv_label:
    raise RuntimeError("找不到 label_dict 或 label_mapping.txt")

# 3) 检查一致性
if num_classes_ck is not None and len(inv_label) != num_classes_ck:
    for i in range(num_classes_ck):
        if i not in inv_label:
            inv_label[i] = f"UNK_{i}"

# 4) 构建模型并加载权重
model = MusicGenreCNN(num_classes=num_classes_ck, input_shape=tuple(input_shape))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 5) 加载音频并提取 Mel + MFCC
y, sr = librosa.load(AUDIO_PATH, sr=22050, duration=30)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512, n_fft=2048)
mel_db = librosa.power_to_db(mel, ref=np.max)
mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=512, n_fft=2048)
print("Mel shape:", mel_db.shape, "MFCC shape:", mfcc.shape)

# 标准化
mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-9)

# 检查并修复宽度不匹配
mel_width = mel_db.shape[1]
mfcc_width = mfcc.shape[1]
if mel_width != mfcc_width:
    print(f"警告: 音频宽度不匹配 (Mel: {mel_width}, MFCC: {mfcc_width})，裁剪到最小宽度")
    min_width = min(mel_width, mfcc_width)
    mel_db = mel_db[:, :min_width]
    mfcc = mfcc[:, :min_width]

# 融合 [148, W]
combined_feat = np.concatenate([mel_db, mfcc], axis=0)
print("Combined feat shape after concat:", combined_feat.shape)

# 固定形状到 TARGET_WIDTH
if combined_feat.shape[1] < TARGET_WIDTH:
    combined_feat = np.pad(combined_feat, ((0, 0), (0, TARGET_WIDTH - combined_feat.shape[1])), mode='constant')
elif combined_feat.shape[1] > TARGET_WIDTH:
    combined_feat = combined_feat[:, :TARGET_WIDTH]
print("Combined feat shape after pad/trim:", combined_feat.shape)

# 增加 batch 和 channel 维度 [1, 1, 148, W]
combined_feat = np.expand_dims(np.expand_dims(combined_feat, axis=0), axis=0)
print("Combined feat shape after expand_dims:", combined_feat.shape)

input_tensor = torch.tensor(combined_feat, dtype=torch.float32)
print("Input tensor shape before interpolate:", input_tensor.shape)

# 调整到模型输入形状（固定为 [148, 1292]）
if input_tensor.shape[2:] != (148, 1292):
    print(f"调整输入形状: {input_tensor.shape[2:]} -> (148, 1292)")
    input_tensor = nnf.interpolate(input_tensor, size=(148, 1292), mode='bilinear', align_corners=False)
print("Input tensor shape after interpolate:", input_tensor.shape)

# 6) 预测
with torch.no_grad():
    outputs = model(input_tensor)
    probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    pred_idx = int(np.argmax(probs))

# ======= 输出 =======
print("\n预测结果: ", inv_label[pred_idx])
print("各类别概率:")
for i, p in enumerate(probs):
    print(f" {i} {inv_label[i]}: {p:.4f}")