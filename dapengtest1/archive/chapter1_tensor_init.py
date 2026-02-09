import torch

x = torch.arange(12).reshape((3,4))

print(x)
print(len(x))
print(x.numel())

print(torch.zeros(2,3,4))
print(torch.ones(2,3,4))
print(torch.rand(10))#均匀分布的随机数
print(torch.randn(10))#标准正态分布（均值为 0，方差为 1）的随机数。
print(torch.tensor([[1,2,3],[2,3,4]]))
