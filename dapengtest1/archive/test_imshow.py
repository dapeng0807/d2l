import matplotlib.pyplot as plt
import numpy as np

# 创建一个简单的二维数组
data = np.random.rand(10, 10) * 255  # 数值范围 [0, 255]

data = np.arange(0, 2500,1).reshape(50,50)   # 数值范围 [0, 255]

# 使用不同的颜色映射展示数据
fig, axes = plt.subplots(1, 2, figsize=(10, 5))

# 使用 'viridis' 颜色映射
pcm1 = axes[0].imshow(data, cmap='Reds')
axes[0].set_title('Viridis Colormap')
fig.colorbar(pcm1, ax=axes[0])

# 使用 'binary' 颜色映射
pcm2 = axes[1].imshow(data, cmap='binary')
axes[1].set_title('Binary Colormap')
fig.colorbar(pcm2, ax=axes[1])

plt.show()