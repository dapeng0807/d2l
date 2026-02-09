import torch
import d2l.torch as d2l

# 创建一个示例输入张量
X = torch.tensor([[1, 2, 3], [4, 5, 1], [7, 1, 1]])  # 假设 0 是填充值
valid_len = torch.tensor([3, 2, 1])  # 每个序列的有效长度
print("输入张量 X:")
print(X)
# 创建序列掩码
mask = d2l.sequence_mask(X, valid_len)

print("输入张量 X:")
print(X)
print("有效长度信息 valid_len:")
print(valid_len)
print("序列掩码:")
print(mask)
print(X == mask)
