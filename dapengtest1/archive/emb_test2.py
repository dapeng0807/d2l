import torch
import torch.nn as nn
import torch.optim as optim

#embedding的含义，是一种层，再训练中学习到的
# 定义简单模型
class SimpleModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super(SimpleModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        embedded = self.embedding(x)
        output = self.fc(embedded.mean(dim=1))
        return output


# 初始化模型、损失函数和优化器
vocab_size = 10
embedding_dim = 5
model = SimpleModel(vocab_size, embedding_dim)
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

print(model.embedding(torch.tensor([1])))

# 模拟训练数据
input_indices = torch.randint(0, vocab_size, (32, 10))
targets = torch.randn(32, 1)

# 训练模型
for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(input_indices)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()

# 查看训练后的嵌入向量
print(model.embedding(torch.tensor([1])))
