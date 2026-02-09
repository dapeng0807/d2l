
import torch

max_len = 10
num_hiddens = 4

a = torch.arange(max_len, dtype=torch.float32).reshape(
    -1, 1)

b = torch.arange(1, num_hiddens, dtype=torch.float32)

X = a / b

print(X)