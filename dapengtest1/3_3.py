import numpy as np
import torch
from torch.utils import data
import d2l.torch as d2l
import torch.nn as nn

true_w = torch.tensor([2, -3.4])
true_b = 4.2

features, labels = d2l.synthetic_data(true_w, true_b, 1000)


def load_array(data_arrays, batch_size, is_train=True):
    dataset = data.TensorDataset(*data_arrays)
    return data.DataLoader(dataset, batch_size, shuffle=is_train)


def load_array2(features1, labels1, batch_size1, is_train=True):
    dataset = data.TensorDataset(features1, labels1)
    return data.DataLoader(dataset, batch_size1, shuffle=is_train)


batch_size = 10
data_iter = load_array((features, labels), batch_size, True)

# print(next(iter(data_iter)))


net = nn.Sequential(nn.Linear(2, 1))
# print(net[0].weight.data.normal_(0, 0.01))
# print(net[0].bias.data.fill_(0))

loss = nn.MSELoss(reduction='sum')
trainer = torch.optim.SGD(net.parameters(), lr=0.001)

num_epochs = 10
for epoch in range(num_epochs):
    for X, y in data_iter:
        l = loss(net(X), y)
        trainer.zero_grad()
        l.backward()

        trainer.step()
    l = loss(net(features), labels)
    print(f'epoch{epoch + 1}, loss{l:f}')



