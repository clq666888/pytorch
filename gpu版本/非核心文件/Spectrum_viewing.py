import numpy as np
import matplotlib.pyplot as plt

# 1. 加载梅尔频谱图文件（关键步骤：读取数据）
# 假设文件和代码在同一文件夹，否则写完整路径（如 "E:/data/mel_spectrogram.npy"）
mel_data = np.load("E:/train_output/mel_features/classical_classical.00028.npy")  # 加载.npy文件中的数组

# 2. 绘制频谱图（用加载的数据）
im = plt.imshow(mel_data, aspect="auto", origin="lower")  # aspect="auto" 适配时间和频率轴比例

# 3. 添加标签和颜色条
plt.title("Mel Spectrogram")
plt.xlabel("Time")
plt.ylabel("Mel bands")
plt.colorbar(im, label="Intensity")  # 颜色条标注强度值

# 4. 显示图像
plt.show()