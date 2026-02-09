import torch

# 逐元素乘法：*（运算符）/ torch.mul()， 各个元素对应相乘
# 这个不是矩乘法，类似于标量*矩阵，矩阵中每个元素都乘以这个标量
# 广播机制：当两个张量形状不同时，PyTorch会自动扩

a = torch.tensor([[1, 2], [3, 4]])  # (2,2)
b = torch.tensor([[5, 6], [7, 8]])  # (2,2)
c = torch.tensor([[1], [2]])  # (2,1)

print(a * b)  # 逐元素相乘 → [[5,12], [21,32]] (2,2)
print(a * c)  # 广播后相乘 → [[1,2], [6,8]] (2,2)

# ===============================================================================================#=====


# 2. 矩阵乘法运算符：@。简化版 torch.matmul，专门用于矩阵 / 张量的 “点积求和” 乘法
# PyTorch 1.0+ 支持，是最推荐的矩阵乘法写法（语法糖）

# 向量 × 向量 → 标量，求内积
v1 = torch.tensor([1, 2, 3])  # (3,)
v2 = torch.tensor([4, 5, 6])  # (3,)
print(v1 @ v2)  # 1×4 + 2×5 + 3×6 = 32 (标量)

# 矩阵 × 矩阵 → 矩阵，矩阵乘法
m1 = torch.randn(2, 3)  # (2,3)
m2 = torch.randn(3, 4)  # (3,4)
print((m1 @ m2).shape)  # (2,4)

# 批量矩阵 × 批量矩阵 → 批量矩阵
b1 = torch.randn(5, 2, 3)  # (批量数5, 2,3)
b2 = torch.randn(5, 3, 4)  # (批量数5, 3,4)
print((b1 @ b2).shape)  # (5,2,4)
# ==============================================================================================#=====
# 基础矩阵乘法：torch.mm()，仅支持二维矩阵的乘法（无广播、无批量支持），是最基础的矩阵乘法
# 输入必须是 2D 张量（(n,m) 和 (m,p)）；
# 输出为 2D 张量 (n,p)；
# 不支持批量、不支持广播、不支持向量（1D 张量）
# 适用场景：仅需对纯二维矩阵做乘法（极少用，推荐用 @ 替代）。
# 注意：效率略高但灵活性差，现代代码中几乎被 @/matmul 取代
m1 = torch.randn(2, 3)  # (2,3)
m2 = torch.randn(3, 4)  # (3,4)
print(torch.mm(m1, m2).shape)  # (2,4)
# 错误：输入是1D向量
# torch.mm(torch.randn(3), torch.randn(3))  # RuntimeError
# 错误：输入是3D批量矩阵
# torch.mm(torch.randn(5,2,3), torch.randn(5,3,4))  # RuntimeError

# ==============================================================================================#=====
# 通用矩阵乘法：torch.matmul()
# @ 的底层实现，支持任意维度张量的乘法（标量、向量、矩阵、批量矩阵），是最通用的乘法接口。
# (n,)	(n,)	()	向量点积 → 标量
# (n,m)	(m,p)	(n,p)	普通矩阵乘法
# (b,n,m)	(b,m,p)	(b,n,p)	批量矩阵乘法
# (b1,n,m)	(b2,m,p)	(b1,b2,n,p)	批量维度广播后乘法
# (n,m)	(b,m,p)	(b,n,p)	单矩阵与批量矩阵广播乘法
# 1. 向量点积
v1 = torch.randn(3)
v2 = torch.randn(3)
print(torch.matmul(v1, v2).shape)  # () 标量

# 2. 批量矩阵乘法（广播）
b1 = torch.randn(2, 3, 4)  # (批量2, 3,4)
b2 = torch.randn(5, 4, 6)  # (批量5, 4,6)
print(torch.matmul(b1, b2).shape)  # (2,5,3,6) → 批量维度广播

# 3. 扩展维度实现批量向量内积（对应之前的问题）
q = torch.randn(512,30)
k = torch.randn(512,30)
print(torch.matmul(q.unsqueeze(1), k.unsqueeze(2)).shape)  # (512,1,1)


# =============================================================================================#=====
# 爱因斯坦求和：torch.einsum()
# 通过 “爱因斯坦求和约定” 描述任意维度的乘法 / 求和操作，是最灵活的接口（可模拟所有乘法方式）。
a = torch.randn(2,3)
b = torch.randn(3,4)
batch_a = torch.randn(5,2,3)
batch_b = torch.randn(5,3,4)

# 1. 模拟逐元素乘法（*）：无求和维度，保留所有维度
einsum_mul = torch.einsum('ij,ij->ij', a, a)  # 等价于 a*a

# 2. 模拟矩阵乘法（@/mm）：收缩j维度
einsum_mm = torch.einsum('ij,jk->ik', a, b)  # 等价于 a@b

# 3. 模拟批量矩阵乘法：保留批量维度b，收缩j维度
einsum_batch_mm = torch.einsum('bij,bjk->bik', batch_a, batch_b)  # 等价于 batch_a@batch_b

# 4. 模拟批量向量内积：收缩d维度，保留b维度
q = torch.randn(512,30)
k = torch.randn(512,30)
einsum_dot = torch.einsum('bd,bd->b', q, k)  # 等价于 (q*k).sum(dim=1)