import torch

x = torch.arange(12)
y = torch.arange(12)
z = torch.arange(12)
beforex = id(x)

beoforez = id(z)

x = x + y
#x+=y
print("idx=", id(x) == beforex)

z += y  #地址居然没有变化，这个和java完全不一样
#print("idz=", id(z) == beoforez)
