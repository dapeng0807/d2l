import torch

a = torch.arange(36).reshape(3, 4, -1)
print(a)
a[2, 0, 0] = 1  #将指定元素改为1
a[0:2, :] = 0  #将第一行，第二行，所有列 的元素改为0
print(a)
