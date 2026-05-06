# predict.py （超级简洁版：只输出预测类别）
import os
import torch
import torch.nn.functional as F
import librosa
import numpy as np

# ====== 配置 ======
MODEL_PATH     = r"E:\train_output\gpu_model\final_model.pth"
AUDIO_PATH     = r"E:\train_output\music_test\test.wav"
LABEL_MAP_PATH = r"E:\train_output\mel_features\label_mapping.txt"
TARGET_WIDTH   = 1292
N_MELS         = 148
HOP_LENGTH     = 256
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ==================

# 载入模型
ck = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
num_classes = ck["num_classes"]
input_shape = ck["input_shape"]

from model_cnn import MusicCNN
model = MusicCNN(num_classes=num_classes, input_shape=input_shape).to(DEVICE)
model.load_state_dict(ck["model_state_dict"])
model.eval()

# 读取 label 映射
label_dict = {}
if os.path.exists(LABEL_MAP_PATH):
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            idx, name = line.split(",", 1)
            label_dict[int(idx)] = name

# 读取音频 + 提取 Mel
y, sr = librosa.load(AUDIO_PATH, sr=22050, duration=30)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH, n_fft=2048)
mel_db = librosa.power_to_db(mel, ref=np.max)
mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)

# 固定宽度
if mel_db.shape[1] < TARGET_WIDTH:
    mel_db = np.pad(mel_db, ((0,0), (0, TARGET_WIDTH - mel_db.shape[1])), mode='constant')
elif mel_db.shape[1] > TARGET_WIDTH:
    mel_db = mel_db[:, :TARGET_WIDTH]

mel_tensor = torch.FloatTensor(mel_db).unsqueeze(0).unsqueeze(0).to(DEVICE)

# 预测
with torch.no_grad():
    logits = model(mel_tensor)
    pred_idx = logits.argmax(1).item()

# 【只输出这一句！】
print(f"The predicted music category is: {label_dict.get(pred_idx, 'Unknown category')}")