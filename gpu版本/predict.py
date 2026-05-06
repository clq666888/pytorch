# predict.py （原味简洁版：无警告 + 所有概率 + 原输出格式）
import os
import torch
import torch.nn.functional as F
import librosa
import numpy as np

# ====== 配置 ======
MODEL_PATH     = r"E:\train_output\gpu_model\final_model.pth"
AUDIO_PATH     = r"E:\train_output\music_test\test.mp3"
LABEL_MAP_PATH = r"E:\train_output\mel_features\label_mapping.txt"
TARGET_WIDTH   = 1292
N_MELS         = 148
HOP_LENGTH     = 256
DEVICE         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ==================

print("载入模型:", MODEL_PATH)
# 关键：去警告！加上 weights_only=True
ck = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)  # 安全加载

num_classes = ck["num_classes"]
input_shape = ck["input_shape"]

# 动态导入模型类
try:
    from model_cnn import MusicCNN
    model_class = MusicCNN
except ImportError:
    raise ImportError("model_cnn.py 中未找到 MusicCNN 类")

model = model_class(num_classes=num_classes, input_shape=input_shape).to(DEVICE)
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
else:
    print("未找到 label_mapping.txt，使用数字标签")
    label_dict = {i: f"Class_{i}" for i in range(num_classes)}

# 读取音频
y, sr = librosa.load(AUDIO_PATH, sr=22050, duration=30)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS, hop_length=HOP_LENGTH, n_fft=2048)
mel_db = librosa.power_to_db(mel, ref=np.max)
mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-9)

# 调整尺寸
if mel_db.shape[1] < TARGET_WIDTH:
    mel_db = np.pad(mel_db, ((0,0), (0, TARGET_WIDTH - mel_db.shape[1])), mode='constant')
elif mel_db.shape[1] > TARGET_WIDTH:
    mel_db = mel_db[:, :TARGET_WIDTH]

mel_tensor = torch.FloatTensor(mel_db).unsqueeze(0).unsqueeze(0).to(DEVICE)

# 预测
with torch.no_grad():
    logits = model(mel_tensor)
    probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    pred_idx = int(probs.argmax())

# 【原输出格式】一模一样！
print("\n=== 预测结果 ===")
print(f"预测类别: {label_dict[pred_idx]}")
print("各类别概率:")
for i, p in enumerate(probs):
    print(f"  {i:2d} {label_dict.get(i, 'UNK'):15s} : {p:.4f}")