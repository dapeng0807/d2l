import torch

# 定义输入张量
input_tensor = torch.Tensor([[2,3]]) # 形状为 (2, 3, 4) 的张量

# 定义归一化的维度
normalized_shape = [2]

# 初始化层归一化模块
layer_norm = torch.nn.LayerNorm(normalized_shape)

# 进行层归一化操作
output = layer_norm(input_tensor)

print("输入张量形状:", input_tensor)
print("输出张量形状:", output)