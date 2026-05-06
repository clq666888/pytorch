import os
import hashlib
import librosa

# 你的训练集文件夹路径
DATASET_DIR = r"E:\music_train"

# 计算音频的哈希值（基于内容）
def audio_hash(file_path, sr=22050, duration=10):
    try:
        y, _ = librosa.load(file_path, sr=sr, duration=duration)
        # 将音频标准化
        y = librosa.util.normalize(y)
        # 生成哈希（这里用 SHA256）
        return hashlib.sha256(y.tobytes()).hexdigest()
    except Exception as e:
        print(f"[跳过] 无法读取: {file_path} ({e})")
        return None

# 主函数
def find_duplicate_audios(root_dir):
    hash_dict = {}
    duplicates = []

    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(('.wav', '.mp3', '.flac')):
                file_path = os.path.join(root, f)
                h = audio_hash(file_path)
                if h:
                    if h in hash_dict:
                        duplicates.append((hash_dict[h], file_path))
                    else:
                        hash_dict[h] = file_path

    print("\n=== 检测完成 ===")
    if duplicates:
        print(f"发现 {len(duplicates)} 组重复文件：\n")
        for i, (f1, f2) in enumerate(duplicates, 1):
            print(f"{i}.")
            print(f"  - {f1}")
            print(f"  - {f2}\n")
    else:
        print("未发现重复文件。")

if __name__ == "__main__":
    find_duplicate_audios(DATASET_DIR)
