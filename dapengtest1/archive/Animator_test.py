import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# 创建一个图形和坐标轴对象
fig, ax = plt.subplots()
x = np.arange(0, 2 * np.pi, 0.1)
line, = ax.plot(x, np.sin(x))


def update(frame):
    line.set_ydata(np.sin(x + frame / 100))
    return line,


# 关闭交互模式
plt.ioff()
# 创建Animator对象（通过FuncAnimation）
ani = FuncAnimation(fig, update, frames=np.arange(0, 20), interval=100, blit=True)

# 显示动画，这样可以避免多余输出
plt.show()
