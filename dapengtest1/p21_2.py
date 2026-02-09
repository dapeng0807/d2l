import os

import numpy as np
import pandas as pd
# from mxnet import gluon, np
# from d2l import mxnet as d2l
from d2l import torch as d2l
import torch

#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')


#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items


data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))


# d2l.plt.hist(data['rating'], bins=5, ec='black')
# d2l.plt.xlabel('Rating')
# d2l.plt.ylabel('Count')
# d2l.plt.title('Distribution of Ratings in MovieLens 100K')
# d2l.plt.show()


#@save
# 将数据分割测试集和训练集
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    # 序列感知分支
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                # 保留时间戳最新的那条记录作为测试数据，测试数据为每个用户一条
                test_items[u] = (i, rating, time)
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        #     value是一个元组(i, rating, time)，需要解包
        test_data = [(key, *value) for key, value in test_items.items()]
        train_data = [item for item in train_list if item not in test_data]
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        mask = [True if x == 1 else False for x in np.random.uniform(
            0, 1, (len(data))) < 1 - test_ratio]
        # mask = [x for x in np.random.uniform(
        #     0, 1, (len(data))) < 1 - test_ratio]
        neg_mask = [not x for x in mask]
        # 非常巧妙，大都是训练集测试集拆分都是这么做的
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data

# 这个写法类似于游戏抽卡，小于1-test_ratio的为true，大于1-test_ratio的为false
# np.random.uniform(0, 1, (len(data))) < 1 - test_ratio


#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users, items, scores = [], [], []
    inter = np.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            # 隐式反馈，用字典存储稀疏矩阵，里面是用户交互过的物品与行为，如点击，曝光，点赞等，他其实没有score
            inter.setdefault(user_index, []).append(item_index)
        else:
            # 显式反馈，用户对物品的评分。
            inter[item_index, user_index] = score
    return users, items, scores, inter


#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    # 读取数据集,获取到dataframe，类似于excel表格的数据
    data, num_users, num_items = read_data_ml100k()
    # 拆分数据集，分训练集，测试集，还是dataframe格式
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    # 训练集格式转换，转换成多个数组，下标对齐
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    # 测试集格式转换
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    # 多个数组转换成dataset，每一项是一个三元组(user, item, rating)
    train_set = torch.utils.data.TensorDataset(
        torch.tensor(np.array(train_u)), torch.tensor(np.array(train_i)), torch.tensor(np.array(train_r)))
    test_set = torch.utils.data.TensorDataset(
        torch.tensor(np.array(test_u)), torch.tensor(np.array(test_i)), torch.tensor(np.array(test_r)))

    train_iter = torch.utils.data.DataLoader(
        train_set, shuffle=True,batch_size=batch_size)
    test_iter = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter


split_and_load_ml100k()