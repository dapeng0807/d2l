import torch

# 创建两个形状相同的张量
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])

# 在第 0 维上进行堆叠
stacked_0 = torch.stack([a, b], dim=0)

stacked_1 = torch.stack([a, b], dim=1)


print("Tensor a:", a)
print("Tensor b:", b)
print("Shape of stacked tensor (dim=0):", stacked_0)
print("Shape of stacked tensor (dim=1):", stacked_1)



