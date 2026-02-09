import torch

x = torch.tensor([1, 2, 3, 4, 5])
y = torch.tensor([2, 3, 4, 5, 6])
print(x + y)
print(x - y)
print(x * y)  #矩阵连结， 元素级乘法（Hadamard 积）。 正常的矩阵计算用@ 而不是*
print(torch.dot(x, y))  #标量，点积，
print(x / y)
print(x ** y)

print(torch.exp(x))

x = x.unsqueeze_(0)
y = y.unsqueeze_(1)
print(x.shape)
print(y.shape)
print(x @ y)  # 代表矩阵乘法
print(x.matmul(y))  #代表矩阵乘法
print(torch.mm(x,y)) #代表矩阵乘法
