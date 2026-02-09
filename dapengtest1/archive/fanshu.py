import torch
from torch import Tensor

a = torch.randn(12)
print(a)
print(a.norm())
print(torch.norm(a))

print(a.abs().sum())

print(torch.abs(a).sum())


b = torch.arange(24).reshape((2,3,4))
print(b)



print(b.len)