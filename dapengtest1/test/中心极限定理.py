import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm  # 用于拟合高斯分布曲线

plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False    # 用来正常显示负号


# --------------------------
# 1. 模拟设置
# --------------------------
np.random.seed(42)  # 固定随机种子，结果可复现
pop_mean = 0.5  # 均匀分布U(0,1)的理论均值
pop_var = 1 / 12  # 均匀分布U(0,1)的理论方差
sample_sizes = [1, 2, 10, 50]  # 不同样本量（n=1时就是原始分布）
n_experiments = 10000  # 实验次数（每次实验抽取n个样本求和）

# --------------------------
# 2. 生成不同样本量的求和结果
# --------------------------
sum_results = {}
for n in sample_sizes:
    # 每次实验：抽取n个[0,1]均匀分布样本，求和
    # 形状：(n_experiments, n) → 每行是一次实验的n个样本
    samples = np.random.uniform(0, 1, size=(n_experiments, n))
    sums = np.sum(samples, axis=1)  # 每次实验的求和结果，形状：(n_experiments,)
    sum_results[n] = sums

# --------------------------
# 3. 可视化对比
# --------------------------
plt.figure(figsize=(12, 8))

# 遍历不同样本量，绘制直方图
for i, n in enumerate(sample_sizes, 1):
    sums = sum_results[n]
    # 计算理论上的高斯分布参数（样本和的均值= n*μ，方差= n*σ²）
    theory_mean = n * pop_mean
    theory_var = n * pop_var
    theory_std = np.sqrt(theory_var)

    # 绘制直方图（归一化，使其面积=1，与概率密度匹配）
    plt.subplot(2, 2, i)
    plt.hist(sums, bins=50, density=True, alpha=0.6, color=f'C{i - 1}', label=f'1样本和分布')

    # 绘制理论高斯分布曲线（用于对比）
    x = np.linspace(sums.min(), sums.max(), 1000)
    gaussian_curve = norm.pdf(x, loc=theory_mean, scale=theory_std)
    plt.plot(x, gaussian_curve, 'k-', linewidth=2, label=f'2理论高斯分布')

    # 图表设置
    plt.title(f'样本量 n = {n}', fontsize=12)
    plt.xlabel('样本和的值', fontsize=10)
    plt.ylabel('概率密度', fontsize=10)
    plt.legend()
    plt.grid(alpha=0.3)

plt.suptitle('中心极限定理模拟：均匀分布样本求和的分布变化', fontsize=14)
plt.tight_layout()
plt.show()