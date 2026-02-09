import hashlib
import os
import tarfile
import time
import zipfile
import requests
import numpy as np
import pandas as pd
import torch
from torch import nn
from d2l import torch as d2l

#@save
DATA_HUB = dict()
DATA_URL = 'http://d2l-data.s3-accelerate.amazonaws.com/'


def download(name, cache_dir=os.path.join('..', 'data')):  #@save
    """下载一个DATA_HUB中的文件，返回本地文件名"""
    assert name in DATA_HUB, f"{name} 不存在于 {DATA_HUB}"
    url, sha1_hash = DATA_HUB[name]
    os.makedirs(cache_dir, exist_ok=True)
    fname = os.path.join(cache_dir, url.split('/')[-1])
    if os.path.exists(fname):
        sha1 = hashlib.sha1()
        with open(fname, 'rb') as f:
            while True:
                data = f.read(1048576)
                if not data:
                    break
                sha1.update(data)
        if sha1.hexdigest() == sha1_hash:
            return fname  # 命中缓存
    print(f'正在从{url}下载{fname}...')
    r = requests.get(url, stream=True, verify=True)
    with open(fname, 'wb') as f:
        f.write(r.content)
    return fname


def download_extract(name, folder=None):  #@save
    """下载并解压zip/tar文件"""
    fname = download(name)
    base_dir = os.path.dirname(fname)
    data_dir, ext = os.path.splitext(fname)
    if ext == '.zip':
        fp = zipfile.ZipFile(fname, 'r')
    elif ext in ('.tar', '.gz'):
        fp = tarfile.open(fname, 'r')
    else:
        assert False, '只有zip/tar文件可以被解压缩'
    fp.extractall(base_dir)
    return os.path.join(base_dir, folder) if folder else data_dir


def download_all():  #@save
    """下载DATA_HUB中的所有文件"""
    for name in DATA_HUB:
        download(name)


DATA_HUB['kaggle_house_train'] = (  #@save
    DATA_URL + 'kaggle_house_pred_train.csv',
    '585e9cc93e70b39160e7921475f9bcd7d31219ce')

DATA_HUB['kaggle_house_test'] = (  #@save
    DATA_URL + 'kaggle_house_pred_test.csv',
    'fa19780a7b011d9b009e8bff8e99922a8ee2eb90')

train_data = pd.read_csv(download('kaggle_house_train'))
test_data = pd.read_csv(download('kaggle_house_test'))

print(train_data.shape)
print(test_data.shape)

all_features = pd.concat((train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))

# 若无法获得测试数据，则可根据训练数据计算均值和标准差
numeric_features = all_features.dtypes[all_features.dtypes != 'object'].index
all_features[numeric_features] = all_features[numeric_features].apply(
    lambda x: (x - x.mean()) / (x.std()))
# 在标准化数据之后，所有均值消失，因此我们可以将缺失值设置为0
all_features[numeric_features] = all_features[numeric_features].fillna(0)

print(all_features.shape)

# “Dummy_na=True”将“na”（缺失值）视为有效的特征值，并为其创建指示符特征
# 默认对所有字符串类型的列  进行独热编码 （通常情况下这里要排除一些偏描述的列）
all_features = pd.get_dummies(all_features, dummy_na=True)
print(all_features.shape)

n_train = train_data.shape[0]

# 把bool的True False 转成 01 然后转成float32
# all_features[:] = all_features[:].astype(int).astype(np.float32)
all_features[:] = all_features[:].astype(np.float32)
device = d2l.try_gpu()
train_features = torch.tensor(all_features[:n_train].values, dtype=torch.float32)
test_features = torch.tensor(all_features[n_train:].values, dtype=torch.float32)
train_labels = torch.tensor(
    train_data.SalePrice.values.reshape(-1, 1), dtype=torch.float32)

train_features = train_features.to(device)
test_features = test_features.to(device)
train_labels = train_labels.to(device)

loss = nn.MSELoss()
in_features = train_features.shape[1]

dropout1, dropout2 = 0.2, 0.6


def linear_block(input, output):
    return nn.Sequential(
        nn.Linear(input, output),
        nn.ReLU(),
        nn.Dropout(0.5))


class DenseBlock(nn.Module):
    def __init__(self, nums, in_features1, out_features1):
        super(DenseBlock, self).__init__()
        layer = []
        for i in range(nums):
            layer.append(linear_block(in_features1 + out_features1 * i, out_features1))
        self.net = nn.Sequential(*layer)

    def forward(self, X):
        for blk in self.net:
            Y = blk(X)
            # resnet是相加，即维度和大小完全一样，每个元素相加。 而densenet是连结，即在通道维度上拼接一起
            # 连接通道维度上每个块的输入和输出,这一步 把 x的channel 与 y的channel相加
            X = torch.cat((X, Y), dim=1)
        return X


size = 2048

# num_channels为当前的通道数
num_channels, growth_rate = in_features, 512
num_convs_in_dense_blocks = [4,4,4,4]
# num_convs_in_dense_blocks = [4,4,4,4]
blks = []
for i, nums in enumerate(num_convs_in_dense_blocks):
    #输入size，--》+8 --》+16--》输出+24--》输出 +32
    blks.append(DenseBlock(nums, num_channels, growth_rate))
    # 上一个稠密块的输出通道数
    num_channels += nums * growth_rate
    # 在稠密块之间添加一个转换层，使通道数量减半
    if i != len(num_convs_in_dense_blocks) - 1:
        # blks.append(nn.Dropout(0.5))
        blks.append(nn.Linear(num_channels, num_channels // 2))
        blks.append(nn.ReLU())
        # blks.append(nn.Dropout(0.5))
        num_channels = num_channels // 2

net = None


def get_net():
    global net
    if net is None:
        net = nn.Sequential(
            *blks,
            nn.Linear(3881, 1)
        )

        def init_weights(m):
            if type(m) == nn.Linear or type(m) == nn.Conv2d:
                nn.init.xavier_uniform_(m.weight)

        net.apply(init_weights)
        return net.to(device)
    return net


print(get_net())
print(id(get_net()))
print(id(get_net()))


def log_rmse(net, features, labels):
    # 为了在取对数时进一步稳定该值，将小于1的值设置为1
    clipped_preds = torch.clamp(net(features), 1, float('inf'))
    rmse = torch.sqrt(loss(torch.log(clipped_preds),
                           torch.log(labels)))
    return rmse.item()


#对于目标值与预期值直接的 变化比例
def mrae_loss(y_hat, y):
    return torch.mean(torch.abs((y_hat - y) / y))


#对于目标值与预期值直接的 变化比例，页可以用log来对比
def log_loss(y_hat, y):
    return torch.mean(torch.abs((torch.log(y_hat / y))))


def log_loss2(y_hat, y):
    y_hat = torch.clamp(y_hat, 1, float('inf'))
    return torch.mean(torch.square(torch.log(y_hat / y)))


def log_loss3(y_hat, y):
    y_hat = torch.clamp(y_hat, 1, float('inf'))
    return loss(torch.log(y_hat), torch.log(y))


def train(net, train_features, train_labels, test_features, test_labels,
          num_epochs, learning_rate, weight_decay, batch_size):
    train_ls, test_ls = [], []
    train_iter = d2l.load_array((train_features, train_labels), batch_size)
    # 这里使用的是Adam优化算法
    optimizer = torch.optim.Adam(net.parameters(),
                                 lr=learning_rate,
                                 weight_decay=weight_decay)
    # optimizer = torch.optim.SGD(net.parameters(), lr=learning_rate)
    for epoch in range(num_epochs):
        net.train()
        for X, y in train_iter:
            optimizer.zero_grad()
            X, y = X.to(device), y.to(device)
            y_hat = net(X)
            # l = loss(y_hat, y)
            l = log_loss3(y_hat, y)
            l.backward()
            optimizer.step()
        train_ls.append(log_rmse(net, train_features, train_labels))
        if test_labels is not None:
            test_ls.append(log_rmse(net, test_features, test_labels))
    return train_ls, test_ls


def get_k_fold_data(k, i, X, y):
    assert k > 1
    fold_size = X.shape[0] // k
    X_train, y_train = None, None
    for j in range(k):
        idx = slice(j * fold_size, (j + 1) * fold_size)
        X_part, y_part = X[idx, :], y[idx]
        if j == i:
            X_valid, y_valid = X_part, y_part
        elif X_train is None:
            X_train, y_train = X_part, y_part
        else:
            X_train = torch.cat([X_train, X_part], 0)
            y_train = torch.cat([y_train, y_part], 0)
    return X_train, y_train, X_valid, y_valid


def k_fold(k, X_train, y_train, num_epochs, learning_rate, weight_decay,
           batch_size):
    train_l_sum, valid_l_sum = 0, 0
    train_total = []
    valid_total = []
    net = get_net()
    print(id(net))

    for i in range(k):
        data = get_k_fold_data(k, i, X_train, y_train)
        # train_features, train_labels, test_features, test_labels = get_k_fold_data(k, i, X_train, y_train)
        # train_features = train_features.to(device)
        # train_labels = train_labels.to(device)
        # test_features = test_features.to(device)
        # test_labels = test_labels.to(device)
        train_ls, valid_ls = train(net, *data, num_epochs,
                                   learning_rate,
                                   weight_decay, batch_size)
        train_l_sum += train_ls[-1]
        valid_l_sum += valid_ls[-1]
        train_total += train_ls
        valid_total += valid_ls

        print(f'折{i + 1}，训练log rmse{float(train_ls[-1]):f}, '
              f'验证log rmse{float(valid_ls[-1]):f}')

    d2l.plot(list(range(1, num_epochs * k + 1)), [train_total, valid_total],
             xlabel='epoch', ylabel='rmse',
             legend=['train', 'valid'], yscale='log', xlim=[1, num_epochs * k + 1])
    return train_l_sum / k, valid_l_sum / k


k, num_epochs, lr, weight_decay, batch_size = 20, 100, 0.00005, 0, 64


# train_l, valid_l = k_fold(k, train_features, train_labels, num_epochs, lr,
#                           weight_decay, batch_size)
# print(f'{k}-折验证: 平均训练log rmse: {float(train_l):f}, '
#       f'平均验证log rmse: {float(valid_l):f}')


def train_and_pred(train_features, test_features, train_labels, test_data,
                   num_epochs, lr, weight_decay, batch_size):
    train_ls, _ = k_fold(k, train_features, train_labels,
                         num_epochs, lr, weight_decay, batch_size)
    net = get_net()
    print(id(net))
    # d2l.plot(np.arange(1, num_epochs + 1), [train_ls], xlabel='epoch',
    #          ylabel='log rmse', xlim=[1, num_epochs], yscale='log')
    # print(f'训练log rmse：{float(train_ls[-1]):f}')
    # 将网络应用于测试集。
    preds = net(test_features).cpu().detach().numpy()
    # 将其重新格式化以导出到Kaggle
    test_data['SalePrice'] = pd.Series(preds.reshape(1, -1)[0])
    submission = pd.concat([test_data['Id'], test_data['SalePrice']], axis=1)
    submission.to_csv(os.path.join('..', 'data') + '/submission.csv', index=False)
    print("done")


t1 = time.time()
train_and_pred(train_features, test_features, train_labels, test_data,
               num_epochs, lr, weight_decay, batch_size)
print(f'cost time={time.time() - t1}')
#提交的网址
# https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/submissions

d2l.plt.show()

#折10，训练log rmse0.459389, 验证log rmse0.173545, kaggle 11分
#折10，训练log rmse1.849918, 验证log rmse1.722782  ，kaggle 9分
#折10，训练log rmse0.346672, 验证log rmse0.071369
#折5，训练log rmse0.061185, 验证log rmse0.064193 kaggle分
#折5，训练log rmse0.057970, 验证log rmse0.064468
#折5，训练log rmse0.056431, 验证log rmse0.057764
#折5，训练log rmse0.054246, 验证log rmse0.060521. kaggle 0.16分， 最高分是0.11
#折5，训练log rmse0.052967, 验证log rmse0.055811
#折20，训练log rmse0.009764, 验证log rmse0.011058 kaggle 0.12323分
#折20，训练log rmse0.009765, 验证log rmse0.010620 kaggle 0.12465
