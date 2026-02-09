import numpy as np
from scipy.spatial import distance_matrix
from d2l import torch as d2l

d2l.set_figsize()


def lin_func(x, n_sample):
    preds = np.zeros((n_sample, x.shape[0]))
    for ii in range(n_sample):
        w = np.random.normal(0, 1, 2)
        y = w[0] + w[1] * x
        preds[ii, :] = y
    return preds


x_points = np.linspace(-5, 5, 50)
outs = lin_func(x_points, 10)
lw_bd = -2 * np.sqrt((1 + x_points ** 2))
up_bd = 2 * np.sqrt((1 + x_points ** 2))


# d2l.plt.fill_between(x_points, lw_bd, up_bd, alpha=0.25)
# d2l.plt.plot(x_points, np.zeros(len(x_points)), linewidth=4, color='black')
# d2l.plt.plot(x_points, outs.T)
# d2l.plt.xlabel("x", fontsize=20)
# d2l.plt.ylabel("f(x)", fontsize=20)
# # d2l.plt.show()


def rbfkernel(x1, x2, ls=4.):  #@save
    # 计算向量之间的距离矩阵
    dist = distance_matrix(np.expand_dims(x1, 1), np.expand_dims(x2, 1))
    # 变成协方差矩阵
    return np.exp(-(1. / ls / 2) * (dist ** 2))

# 构建一个向量
x_points = np.linspace(0, 5, 50)
# 得到一个均值为0,协方差矩阵的多元高斯分布
meanvec = np.zeros(len(x_points))
covmat = rbfkernel(x_points, x_points, 1)

# 从中抽样5个随机样本（50维度向量）,这些样本服从多元高斯分布
prior_samples = np.random.multivariate_normal(meanvec, covmat, size=5)
d2l.plt.plot(x_points, prior_samples.T, alpha=0.5)
d2l.plt.show()
