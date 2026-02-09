import matplotlib.pyplot as plt
import numpy as np

# 创建网格数据
x = np.linspace(-10, 10, 100)
y = np.linspace(-10, 10, 100)
X, Y = np.meshgrid(x, y)
Z = X**2 + Y**2

# 绘制等高线图
plt.clabel(plt.contour(X, Y, Z))

# 显示图形
plt.show()