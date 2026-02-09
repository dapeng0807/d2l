import numpy as np
import torch

# 创建两个矩阵
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])

# 矩阵乘法
c = a @ b
print(c)
a = torch.tensor(a)
b = torch.tensor(b)
print(torch.mm(a, b))
print(a @ b)
print(a * b)
