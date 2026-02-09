import torch

a = torch.arange(24).reshape((2, 3, 4))

print(a)
b = a.sum(axis=0)
print(b)
print(b.shape)  #axis =0 ，意味着0这个维度消逝，以这个维度为基准，把其他元素加起来。 即一行为基准，把列加起来

c = a.sum(axis=2)
print(c)

d = a.sum(axis=1)
print(d)

e = a.sum(axis=1, keepdims=True)  #保持数组的维度，那一维变成了1
print(e)
print(e.shape)

# x= torch.arange(12).reshape((3,4))
# print(x/x.sum(axis=1))