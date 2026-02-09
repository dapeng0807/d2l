import torch

a = torch.arange(24).reshape((2, 3, 4))
b = a.clone()
print(a)
print(a * b)  #矩阵个对应的元素 互相相乘
