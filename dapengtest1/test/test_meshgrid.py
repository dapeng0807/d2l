import torch

# 创建两个一维张量
x = torch.tensor([1, 2, 3])
y = torch.tensor([4, 5, 6])

# 使用torch.meshgrid创建网格坐标，默认索引方式为'ij'
# grid_x, grid_y = torch.meshgrid(x, y,indexing='ij')
grid_x, grid_y = torch.meshgrid(x, y,indexing='xy')

print("Grid X:")
print(grid_x)
print("Grid Y:")
print(grid_y)