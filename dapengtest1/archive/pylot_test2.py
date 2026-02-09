import numpy as np
import matplotlib.pyplot as plt


# 定义原始函数
def f(x):
    return x ** 3 - 1 / x


# 数值近似求导（中心差分法）
def numerical_derivative(f, x, h=1e-7):
    return (f(x + h) - f(x - h)) / (2 * h)


# 在 x=1 处求导数值（切线斜率）
x_tangent = 1
slope_at_x_tangent = numerical_derivative(f, x_tangent)

# 计算切线上的点 (x_tangent, f(x_tangent))
y_tangent = f(x_tangent)

# 创建一个x值的数组用于绘图
x_values = np.linspace(0, 2, 100)

# 计算原始函数在x_values上的y值
y_values = f(x_values)

# 计算切线上对应x_values的y值
y_tangent_line = slope_at_x_tangent * (x_values - x_tangent) + y_tangent

# 绘制原始函数和切线
plt.plot(x_values, y_values, label='f(x) = x^2')
plt.plot(x_values, y_tangent_line, 'r--', label='Tangent line at x=1')

# 添加标记点 (x_tangent, y_tangent)
plt.plot(x_tangent, y_tangent, 'ro')

# 添加图例和标签
plt.legend()
plt.xlabel('x')
plt.ylabel('y')
plt.title('Function f(x) = x^2 and its Tangent Line at x=1')

# 显示图形
plt.show()