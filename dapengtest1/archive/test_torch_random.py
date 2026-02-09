import torch

# 示例 1：使用标量均值和标准差生成一个随机数
random_num = torch.normal(mean=0.0, std=1.0,size=(1,1))
print("示例 1: 单个随机数", random_num)

# 示例 2：使用标量均值和张量标准差生成张量
std_tensor = torch.tensor([1.0, 2.0, 3.0])
tensor1 = torch.normal(mean=0.0, std=std_tensor)
print("示例 2: 用标量均值和张量标准差生成的张量", tensor1)

# 示例 3：使用张量均值和标量标准差生成张量
mean_tensor = torch.tensor([1.0, 2.0, 3.0])
tensor2 = torch.normal(mean=mean_tensor, std=1.0)
print("示例 3: 用张量均值和标量标准差生成的张量", tensor2)

# 示例 4：使用张量均值和张量标准差生成张量
mean_tensor_2 = torch.tensor([1.0, 2.0, 3.0])
std_tensor_2 = torch.tensor([0.1, 0.2, 0.3])
tensor3 = torch.normal(mean=mean_tensor_2, std=std_tensor_2)
print("示例 4: 用张量均值和张量标准差生成的张量", tensor3)

# 示例 5：指定形状生成张量
tensor4 = torch.normal(mean=0.0, std=1.0, size=(2, 3))
print("示例 5: 指定形状生成的张量", tensor4)