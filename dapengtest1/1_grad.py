import torch

x = torch.arange(4.0, requires_grad=True)
print(x)

print(x.grad)
y = torch.dot(x, x)
print(y)
y.backward()
print(x.grad)
print(x.grad == 2 * x)
#x.grad.zero_() #如果梯度不清零，前面的会累加过来
x.grad.zero_()
print("==============")
y = x * x
print(y)
y = y.sum()
print(y)
y.backward()
print(x.grad == 2 * x)
print(x.grad)
x.grad.zero_()
print("==============")
y = x.sum()
y.backward()
print(x.grad)
