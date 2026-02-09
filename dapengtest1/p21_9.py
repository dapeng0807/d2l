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


class FM(nn.Module):
    def __init__(self, field_dims, num_factors):
        super(FM, self).__init__()
        # one hot 编码后总的特征数
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        # self.linear_layer = nn.Dense(1, use_bias=True)
        self.linear_layer = nn.Linear(1, 1, bias=True)

    def forward(self, x):
        # 0.5（和的平方-平方的）和 等于两两不同特征交叉项之和
        square_of_sum = torch.sum(self.embedding(x), axis=1) ** 2
        sum_of_square = torch.sum(self.embedding(x) ** 2, axis=1)
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdim=True)
        x = torch.sigmoid(x)
        return x


# 在 DataLoader 中使用 collate_fn 转换数据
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
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=0, collate_fn=collate_fn)
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=0, collate_fn=collate_fn)

devices = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)
# net.initialize(init.Xavier(), ctx=devices)
lr, num_epochs, optimizer = 0.02, 30, 'adam'
# trainer = Trainer(net.collect_params(), optimizer, {'learning_rate': lr})
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = torch.nn.BCEWithLogitsLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)

d2l.plt.show()
