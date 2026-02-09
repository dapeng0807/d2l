import torch

x = torch.arange(12).reshape(3, 4)
y = torch.randn(3, 4)
print(torch.cat((x, y), dim=0))  ##增加到0维度的轴上，以行为准，增加的是行，行行。就是shape的第0个元素会增加数值
print(torch.cat((x, y), dim=1))  #增加列

print(x == y)
print((x == y).type(torch.int))
print(torch.version)