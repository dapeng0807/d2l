import torch

a = torch.ones(2, 2)
x = torch.ones(2, 2)
b = a.numpy()

print(type(a), type(b))

a += x
print(a)
print(b)  #可以看到b也发生变化了，说明numpy 和tensor 共享内存
