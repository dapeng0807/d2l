import torch
import time

# 同步数据到GPU 与异步数据到GPU的差别
# 模拟数据
data = torch.randn(50000, 50000)
weights = torch.randn(1000, 1000).cuda()

# 异步传输数据到GPU
start_time = time.time()
data_gpu = data.cuda(non_blocking=True)

# 在数据传输的同时，GPU可以进行其他操作
# 这里简单模拟一些计算

for _ in range(100):
    result = torch.matmul(weights, weights)
torch.cuda.synchronize()
end_time = time.time()
print(f"异步操作耗时: {end_time - start_time} 秒")

# 同步传输数据到GPU
start_time = time.time()
data_gpu = data.cuda()
for _ in range(100):
    result = torch.matmul(weights, weights)
torch.cuda.synchronize()
end_time = time.time()
print(f"同步操作耗时: {end_time - start_time} 秒")