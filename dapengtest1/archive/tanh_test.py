import numpy as np
import matplotlib.pyplot as plt

# 定义范围
x = np.linspace(-3, 3, 500)
y_positive = np.sqrt(x**2 - 1)  # 上半部分
y_negative = -np.sqrt(x**2 - 1)  # 下半部分

# 绘制双曲线
plt.plot(x, y_positive, label='x^2 - y^2 = 1 (upper branch)', color='blue')
plt.plot(x, y_negative, label='x^2 - y^2 = 1 (lower branch)', color='blue')

# 绘制渐近线
x_asymptote = np.linspace(-3, 3, 500)
y1 = x_asymptote  # 渐近线 y = x
y2 = -x_asymptote  # 渐近线 y = -x
plt.plot(x_asymptote, y1, '--', color='red', label='Asymptotes')
plt.plot(x_asymptote, y2, '--', color='red')

# 设置图形属性
plt.axhline(0, color='black', linewidth=0.5, linestyle='--')  # x轴
plt.axvline(0, color='black', linewidth=0.5, linestyle='--')  # y轴
plt.title('Hyperbola: x^2 - y^2 = 1')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid()
plt.axis('equal')
plt.show()