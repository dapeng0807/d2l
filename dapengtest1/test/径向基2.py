import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 真实函数：sin(2πx)
def true_function(x):
    return np.sin(2 * np.pi * x)

# 生成观测数据点（带噪声）
np.random.seed(42)  # 为了结果可重现
x_obs = np.array([0.1, 0.2, 0.35, 0.5, 0.6, 0.75, 0.85, 0.95])
y_true = true_function(x_obs)
noise = np.random.normal(0, 0.1, size=y_true.shape)
y_obs = y_true + noise

# RBF 函数：高斯型
def rbf(x, center, sigma):
    return np.exp(-((x - center)**2) / (2 * sigma**2))

# 定义 RBF 拟合参数
sigma = 0.1  # RBF 宽度参数
centers = x_obs  # 使用观测点作为 RBF 中心

# 构建 RBF 矩阵（设计矩阵）
def build_rbf_matrix(x_data, centers, sigma):
    n = len(x_data)
    m = len(centers)
    phi = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            phi[i, j] = rbf(x_data[i], centers[j], sigma)
    return phi

# 求解权重
phi_matrix = build_rbf_matrix(x_obs, centers, sigma)
weights = np.linalg.solve(phi_matrix, y_obs)  # 求解 Phi * w = y

# 生成密集的 x 值用于绘制平滑曲线
x_dense = np.linspace(0, 1, 200)
y_true_dense = true_function(x_dense)

# 计算 RBF 拟合曲线
y_rbf_dense = np.zeros_like(x_dense)
for i, x in enumerate(x_dense):
    for j, center in enumerate(centers):
        y_rbf_dense[i] += weights[j] * rbf(x, center, sigma)

# 绘制结果
plt.figure(figsize=(12, 8))

# 绘制真实函数
plt.plot(x_dense, y_true_dense, '--', label='真实函数 $f(x) = \sin(2\pi x)$', color='red', linewidth=2)

# 绘制 RBF 拟合曲线
plt.plot(x_dense, y_rbf_dense, '-', label='RBF 拟合曲线', color='blue', linewidth=2)

# 绘制观测点
plt.scatter(x_obs, y_obs, color='black', s=100, label='观测点（带噪声）', zorder=5)

# 绘制 RBF 基函数（为了直观显示局部性）
for i, center in enumerate(centers):
    rbf_curve = rbf(x_dense, center, sigma) * weights[i]
    plt.plot(x_dense, rbf_curve, '--', alpha=0.3, color='gray', linewidth=1)

plt.title('径向基函数 (RBF) 曲线拟合示例\n使用高斯型 RBF，宽度参数 σ=0.1', fontsize=14)
plt.xlabel('x', fontsize=12)
plt.ylabel('y', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(-1.5, 1.5)

# 添加说明文本
plt.text(0.02, 1.3, f'使用 {len(centers)} 个 RBF 基函数\n权重通过线性求解得到',
         bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))

plt.tight_layout()
plt.show()

# 输出权重信息
print("RBF 拟合权重 w = ", weights)
print(f"拟合误差 (MSE): {np.mean((y_obs - true_function(x_obs))**2):.4f}")
print(f"RBF 拟合误差 (MSE): {np.mean((y_obs - np.dot(phi_matrix, weights))**2):.8f}")



