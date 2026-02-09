import math
import matplotlib.pyplot as plt
import torch


def f(x):
    return torch.sin(x)


a = torch.arange(-2, 2, 0.1)
print(a)
# a.requires_grad = True
a.requires_grad_(True)
b = f(a)
print(b)
c = b.sum().backward()
print(a.grad)
plt.plot(a.detach().numpy(),b.detach().numpy())
plt.plot(a.detach().numpy(),a.grad.detach().numpy())
plt.show()