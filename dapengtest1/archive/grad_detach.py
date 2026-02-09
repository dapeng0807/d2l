import torch

x = torch.arange(4.0, requires_grad=True)
print(x)

y = x * x
u = y.detach()  #把U当做常亮，不计算后续对x的梯度
z = u * x

z.sum().backward()
print(x.grad == u)

print("=====================")


def f(a):
    b = a * 2
    while b.norm() < 1000:
        b = b * 2
    if b.sum() > 0:
        c = b
    else:
        c = 100 * b
    return c


a = torch.randn(size=(4,4),requires_grad=True)
print(a)
d = f(a)
d.sum().backward()
print(d)
print(a.grad == d / a)
