import math
import os
import gpytorch
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import optimize
from scipy.spatial import distance_matrix
from d2l import torch as d2l


def data_maker1(x, sig):
    return np.sin(x) + 0.5 * np.sin(4 * x) + np.random.randn(x.shape[0]) * sig


sig = 0.25
train_x, test_x = np.linspace(0, 5, 50), np.linspace(0, 5, 500)
train_y, test_y = data_maker1(train_x, sig=sig), data_maker1(test_x, sig=0.)

# # 使用d2l库中的绘图函数绘制训练数据散点图
# d2l.plt.scatter(train_x, train_y)
# # 绘制测试数据的真实曲线（无噪声）
# d2l.plt.plot(test_x, test_y)
# d2l.plt.xlabel("x", fontsize=20)
# d2l.plt.ylabel("Observations y", fontsize=20)
# # d2l.plt.show()


# mean = np.zeros(test_x.shape[0])
# # 用高斯核即径向基函数计算协方差矩阵
# cov = d2l.rbfkernel(test_x, test_x, ls=0.2)
# # 从多元高斯分布中抽取5个样本
# prior_samples = np.random.multivariate_normal(mean=mean, cov=cov, size=5)
#
# # d2l.plt.plot(test_x, prior_samples.T, color='black', alpha=0.5)
# # d2l.plt.plot(test_x, mean, linewidth=2.)
# # # np.diag(cov) 得到协方差矩阵的对角线元素，即每个点的方差，也就是方差1
# # d2l.plt.fill_between(test_x, mean - 2 * np.diag(cov), mean + 2 * np.diag(cov),
# #                      alpha=0.25)
# # d2l.plt.show()

ell_est = 0.4
post_sig_est = 0.5


def neg_MLL(pars):
    #pars (theta 超参数长度尺度l, sigma 噪声标准差)
    # 构建协方差矩阵nxn
    K = d2l.rbfkernel(train_x, train_x, ls=pars[0])
    #K + pars[1] ** 2 * np.eye(train_x.shape[0]) 协方差矩阵加上噪声项
    # np.linalg.inv 矩阵求逆
    # train_y @ A-1 @ train_y 计算 y^T * A-1 * y
    kernel_term = -0.5 * train_y @ np.linalg.inv(K + pars[1] ** 2 * np.eye(train_x.shape[0])) @ train_y
    logdet = -0.5 * np.log(np.linalg.det(K + pars[1] ** 2 * np.eye(train_x.shape[0])))
    const = -train_x.shape[0] / 2. * np.log(2 * np.pi)

    return -(kernel_term + logdet + const)


# 这是高斯过程回归中典型的模型选择步骤，用于自动学习最优的核函数超参数
# 这段代码实现了高斯过程回归(Gaussian Process Regression)中的超参数优化功能。
# 主要功能概述
# 目标: 通过最大化对数边缘似然来学习高斯过程的最优超参数
# 方法: 最小化负对数边缘似然函数
learned_hypers = optimize.minimize(neg_MLL, x0=np.array([ell_est, post_sig_est]),
                                   bounds=((0.01, 10.), (0.01, 10.)))
# 输出学习到的高斯核的超参数值,
ell = learned_hypers.x[0]
# 输出学习到的观测噪声的标准差
post_sig_est = learned_hypers.x[1]
print('Learned length scale ell:', ell)
print('Learned noise std sigma:', post_sig_est)

K_x_xstar = d2l.rbfkernel(train_x, test_x, ls=ell)
K_x_x = d2l.rbfkernel(train_x, train_x, ls=ell)
K_xstar_xstar = d2l.rbfkernel(test_x, test_x, ls=ell)

# 把test_x作为新的观测点，计算后验预测分布的均值和协方差矩阵
# 简言之，post_mean均值函数 是利用训练数据学习到的对真实函数的最优预测估计。
post_mean = K_x_xstar.T @ np.linalg.inv((K_x_x + post_sig_est ** 2 * np.eye(train_x.shape[0]))) @ train_y
post_cov = K_xstar_xstar - K_x_xstar.T @ np.linalg.inv((K_x_x + post_sig_est ** 2 * np.eye(train_x.shape[0]))) @ K_x_xstar


lw_bd = post_mean - 2 * np.sqrt(np.diag(post_cov))
up_bd = post_mean + 2 * np.sqrt(np.diag(post_cov))


# d2l.plt.scatter(train_x, train_y)
# d2l.plt.plot(test_x, test_y, linewidth=2.)
# d2l.plt.plot(test_x, post_mean, linewidth=2.)
# d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
# d2l.plt.legend(['Observed Data', 'True Function', 'Predictive Mean', '95% Set on True Func'])
# d2l.plt.show()

lw_bd_observed = post_mean - 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)
up_bd_observed = post_mean + 2 * np.sqrt(np.diag(post_cov) + post_sig_est ** 2)

# 从后验预测分布中抽取20个样本
post_samples = np.random.multivariate_normal(post_mean, post_cov, size=20)
d2l.plt.scatter(train_x, train_y)
d2l.plt.plot(test_x, test_y, linewidth=2.)
d2l.plt.plot(test_x, post_mean, linewidth=2.)
# d2l.plt.plot(test_x, post_samples.T, color='gray', alpha=0.25)
d2l.plt.fill_between(test_x, lw_bd, up_bd, alpha=0.25)
plt.legend(['Observed Data', 'True Function', 'Predictive Mean', 'Posterior Samples'])
d2l.plt.show()