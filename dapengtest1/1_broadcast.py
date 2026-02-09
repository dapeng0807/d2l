import numpy
import torch

a = torch.arange(3).reshape((3,1))
b = torch.arange(2).reshape((1,2))

a=torch.cat((a,a),dim=1)
b=torch.cat((b,b,b),dim=0)

print(a)
print(b)
print(a+b)


y = torch.tensor([[0.1, 0.3, 0.6],
                  [0.3, 0.2, 0.5],
                  [0.3, 0.5, 0.9]])

#索引里面  索引 操作。
print(y[[0, 1], [0, 0]])
print(y[[0, 1, 2], [0, 1, 2]])  #取了元素对角线的位置
