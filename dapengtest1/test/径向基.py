import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# --------------------------
# 1. 生成目标曲线的采样点（模拟不规则曲线）
# --------------------------
np.random.seed(42)  # 固定随机种子，保证结果可复现
x = np.linspace(0, 10, 50)  # x范围：0到10，50个点
# 生成一条不规则曲线（模拟真实场景中的目标曲线）
y_true = 3 * np.sin(x / 2) + 0.5 * x + np.random.normal(0, 0.3, size=len(x))  # 带轻微噪声


# --------------------------
# 2. 定义径向基函数（高斯RBF）
# --------------------------
def gaussian_rbf(x, c, gamma):
    """
    高斯径向基函数
    x: 输入x值（可以是数组）
    c: 基函数的中心
    gamma: 带宽参数（控制函数宽窄，gamma越大越窄）
    """
    return np.exp(-gamma * (x - c) ** 2)


# --------------------------
# 3. 设置RBF参数并构建拟合模型
# --------------------------
# 选择基函数的中心（在x范围内均匀选5个中心，中心越多拟合越精细）
centers = np.linspace(1, 9, 5)  # [1, 3, 5, 7, 9]
gamma = 0.5  # 带宽参数（可调整：值越大，基函数越"窄"，局部性越强）

# 构建设计矩阵（每个基函数在所有x点上的取值）
# 形状：(len(x), len(centers))，每行对应一个x，每列对应一个基函数
design_matrix = np.array([gaussian_rbf(x, c, gamma) for c in centers]).T

# 求解权重（通过最小二乘拟合，让RBF组合逼近目标y_true）
# w = (X^T X)^(-1) X^T y（线性回归的正规方程解）
weights = np.linalg.inv(design_matrix.T @ design_matrix) @ design_matrix.T @ y_true

# --------------------------
# 4. 计算单个基函数和整体拟合结果
# --------------------------
# 单个基函数的曲线（带权重）
rbf_curves = [weights[i] * gaussian_rbf(x, centers[i], gamma) for i in range(len(centers))]

# 整体拟合曲线（所有基函数叠加）
y_pred = np.sum(rbf_curves, axis=0)

# --------------------------
# 5. 可视化结果
# --------------------------
plt.figure(figsize=(12, 8))

# 绘制原始目标点
plt.scatter(x, y_true, color='red', label='原始数据点', alpha=0.6)

# 绘制每个径向基函数的曲线（带权重）
colors = ['blue', 'green', 'orange', 'purple', 'cyan']
for i in range(len(centers)):
    plt.plot(x, rbf_curves[i], color=colors[i], linestyle='--',
             label=f'基函数 {i + 1} (中心={centers[i]:.1f})')

# 绘制整体拟合曲线
plt.plot(x, y_pred, color='black', linewidth=2, label='RBF叠加拟合曲线')

# 图表设置
plt.xlabel('x', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.title('径向基函数（RBF）拟合曲线示例', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
plt.show()
