import numpy as np

# 1. 定义原矩阵W
W = np.array([[1, 1],
              [-1, 2]])
print("原矩阵W：")
print(W)
print("-" * 30)

# 2. 调用numpy的svd函数计算分解
# full_matrices=False 表示返回紧凑形式的U和V（2×2），符合我们手动计算的结果
U, Sigma, V_T = np.linalg.svd(W, full_matrices=False)

# 3. 输出分解后的各个组件
print("左奇异向量矩阵U：")
print(np.round(U, 4))  # 保留4位小数，方便对比
print("-" * 30)

print("奇异值（一维数组）：", np.round(Sigma, 4))
# 将奇异值转为对角矩阵Σ
Sigma_mat = np.diag(Sigma)
print("奇异值矩阵Σ：")
print(np.round(Sigma_mat, 4))
print("-" * 30)

print("右奇异向量矩阵的转置V^T：")
print(np.round(V_T, 4))
print("-" * 30)

# 4. 验证：U × Σ × V^T 是否近似等于原矩阵W
# W_reconstruct = np.dot(U, np.dot(Sigma_mat, V_T))
W_reconstruct = U @ Sigma_mat @ V_T
print("重构矩阵 U·Σ·V^T（近似原矩阵）：")
print(np.round(W_reconstruct, 4))