import torch
import torch.nn as nn

# 定义词汇表大小和嵌入维度
vocab_size = 10  # 假设词汇表中有 1000 个不同的词
embedding_dim = 8  # 每个词的嵌入向量维度为 100

# 创建 Embedding 层
embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)

# 输入一个整数索引序列
input_indices = torch.tensor([1, 2, 3, 4], dtype=torch.long)

# 获取对应的嵌入向量
embedded_vectors = embedding(input_indices)

print("输入的整数索引序列:", input_indices)
print("对应的嵌入向量形状:", embedded_vectors.shape)
print("嵌入向量:", embedded_vectors)