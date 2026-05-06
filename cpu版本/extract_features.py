# extract_features.py (改进版 - 修复宽度不匹配)
import os
import librosa
import numpy as np
import csv
from sklearn.model_selection import train_test_split
from collections import Counter

# -------- 配置（按需修改） --------
data_dir = r"E:\music_train"                     # 原始音频目录，子文件夹为类别名
output_dir = r"E:\train_output\mel_features"     # 输出 mel npy + csv + label_mapping
os.makedirs(output_dir, exist_ok=True)

TARGET_WIDTH = 1292  # 目标时间维度（基于30s音频，hop_length=512）
N_MFCC = 20          # MFCC系数数量
# ------------------------------------

train_csv = os.path.join(output_dir, "train.csv")
val_csv = os.path.join(output_dir, "val.csv")
mapping_txt = os.path.join(output_dir, "label_mapping.txt")

# 获取类别（按 sorted 固定顺序）
label_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
if not label_names:
    raise RuntimeError("没有找到任何子文件夹作为类别，请检查 data_dir")

label_dict = {name: idx for idx, name in enumerate(label_names)}
print("类别映射 (name -> idx):", label_dict)

all_data = []  # list of (feature_path, label)
class_counts = Counter()  # 统计每个类别的样本数

for label_name in label_names:
    class_dir = os.path.join(data_dir, label_name)
    for fname in sorted(os.listdir(class_dir)):
        if not fname.lower().endswith(('.mp3', '.wav', '.flac', '.ogg', '.m4a')):
            continue
        fpath = os.path.join(class_dir, fname)
        try:
            y, sr = librosa.load(fpath, duration=30, sr=22050)
            
            # 提取 Mel 谱图（指定参数一致）
            mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, hop_length=512, n_fft=2048)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            
            # 提取 MFCC（指定相同参数）
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, hop_length=512, n_fft=2048)
            
            # 标准化
            mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-9)
            
            # 检查并修复宽度不匹配
            mel_width = mel_db.shape[1]
            mfcc_width = mfcc.shape[1]
            if mel_width != mfcc_width:
                print(f"警告: {fpath} 宽度不匹配 (Mel: {mel_width}, MFCC: {mfcc_width})，裁剪到最小宽度")
                min_width = min(mel_width, mfcc_width)
                mel_db = mel_db[:, :min_width]
                mfcc = mfcc[:, :min_width]
            
            # 融合特征 [128 + 20, width] = [148, width]
            combined_feat = np.concatenate([mel_db, mfcc], axis=0)
            
            # 固定形状：填充或裁剪宽度到 TARGET_WIDTH
            current_width = combined_feat.shape[1]
            if current_width < TARGET_WIDTH:
                pad_width = TARGET_WIDTH - current_width
                combined_feat = np.pad(combined_feat, ((0, 0), (0, pad_width)), mode='constant')
            elif current_width > TARGET_WIDTH:
                combined_feat = combined_feat[:, :TARGET_WIDTH]
            
            feature_name = f"{label_name}_{os.path.splitext(fname)[0]}.npy"
            feature_path = os.path.join(output_dir, feature_name)
            np.save(feature_path, combined_feat)
            all_data.append((feature_path, label_dict[label_name]))
            class_counts[label_name] += 1
            print("已处理:", fpath)
        except Exception as e:
            print("处理出错:", fpath, "错误:", e)

if not all_data:
    raise RuntimeError("没有成功生成任何特征，请检查音频文件和权限")

# 打印类别样本统计
print("每个类别样本数:", dict(class_counts))
if max(class_counts.values()) / min(class_counts.values()) > 2:
    print("警告: 类别不平衡，考虑过采样或加权损失")

# 划分训练/验证（80/20）
labels = [t[1] for t in all_data]
train_data, val_data = train_test_split(all_data, test_size=0.15, stratify=labels, random_state=42)

def save_csv(data_list, path):
    with open(path, "w", newline='', encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature_path", "label"])
        w.writerows(data_list)

save_csv(train_data, train_csv)
save_csv(val_data, val_csv)

# 保存类别映射文件（按编号顺序）
with open(mapping_txt, "w", encoding="utf-8") as f:
    for name, idx in sorted(label_dict.items(), key=lambda x: x[1]):
        f.write(f"{idx},{name}\n")

print("完成：train.csv, val.csv, label_mapping.txt 已生成于", output_dir)
print(f"训练集: {len(train_data)} 条, 验证集: {len(val_data)} 条")