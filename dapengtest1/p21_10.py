import hashlib
import os
import random

from d2l import torch as d2l
import torch
from torch import nn
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F
from collections import defaultdict

from dapengtest1 import p21_8


class DeepFM(nn.Module):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super(DeepFM, self).__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1, bias=True)
        input_dim = self.embed_output_dim = len(field_dims) * num_factors
        layers = []
        for dim in mlp_dims:
            # self.mlp.add(nn.Dense(dim, 'relu', True, in_units=input_dim))
            layers.append(nn.Linear(input_dim, dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(drop_rate))
            input_dim = dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        embed_x = self.embedding(x)
        square_of_sum = torch.sum(embed_x, dim=1) ** 2
        sum_of_square = torch.sum(embed_x ** 2, dim=1)
        # inputs = torch.reshape(embed_x, (-1, self.embed_output_dim))
        inputs = embed_x.reshape(-1, self.embed_output_dim)
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdims=True) \
            + self.mlp(inputs)
        x = torch.sigmoid(x)
        return x

    def _init_weights(self):
        for c in [self.embedding, self.fc]:
            nn.init.normal_(c.weight, mean=0.0, std=0.01)

        for module in self.fc:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        for module in self.mlp.children():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)


def collate_fn(batch):
    features, labels = zip(*batch)
    # 转换为张量
    features = torch.tensor(features, dtype=torch.long)
    labels = torch.tensor(labels, dtype=torch.float)
    return features, labels


batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = p21_8.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = p21_8.CTRDataset(os.path.join(data_dir, 'test.csv'),
                             feat_mapper=train_data.feat_mapper,
                             defaults=train_data.defaults)
field_dims = train_data.field_dims
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=0, collate_fn=collate_fn)
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=False, batch_size=batch_size,
    num_workers=0, collate_fn=collate_fn)
devices = d2l.try_all_gpus()
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])
# net.initialize(init.Xavier(), ctx=devices)
net._init_weights()  # 应用权重初始化
lr, num_epochs, optimizer = 0.01, 30, 'adam'
trainer = torch.optim.Adam(net.parameters(), lr=lr)
# loss = gluon.loss.SigmoidBinaryCrossEntropyLoss()
loss = torch.nn.BCEWithLogitsLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)

d2l.plt.show()
