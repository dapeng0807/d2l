import random

from d2l import torch as d2l
import torch
from torch import nn
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F

from dapengtest1 import p21_5, p21_6, p21_2, p21_6_for_217


class Caser(nn.Module):
    def __init__(self, num_factors, num_users, num_items, L=5, d_h=16,
                 d_v=4, drop_ratio=0.05, **kwargs):
        super(Caser, self).__init__(**kwargs)
        # 用户 （m,k)
        self.P = nn.Embedding(num_users, num_factors)
        # 物品向量（n,k)
        self.Q = nn.Embedding(num_items, num_factors)
        # d_h=水平卷积层的输出通道数，d_v=垂直卷积层的输出通道数
        self.d_v, self.d_h = d_v, d_h
        # 垂直卷积层
        # self.conv_v = nn.Conv2d(d_prime, (L, 1), in_channels=1)
        self.conv_v = nn.Conv2d(in_channels=1, out_channels=d_v, kernel_size=(L, 1))
        # 水平卷积层
        h = [i + 1 for i in range(L)]
        self.conv_h, self.max_pool = nn.ModuleList(), nn.ModuleList()
        for i in h:
            # self.conv_h.add(nn.Conv2d(d, (i, num_factors), in_channels=1))
            self.conv_h.append(nn.Conv2d(in_channels=1, out_channels=d_h, kernel_size=(i, num_factors)))
            self.max_pool.append(nn.MaxPool1d(L - i + 1))
        # 全连接层
        self.fc1_dim_v, self.fc1_dim_h = d_v * num_factors, d_h * len(h)
        #
        # self.fc = nn.Dense(in_units=d_prime * num_factors + d * L,
        #                    activation='relu', units=num_factors)
        self.fc = nn.Sequential(
            nn.Linear(d_v * num_factors + d_h * L, num_factors),
            # nn.Linear(fc1_dim_v, num_factors),
            nn.ReLU()
        )
        # 扩展物品向量？
        self.Q_prime = nn.Embedding(num_items, num_factors * 2)
        self.b = nn.Embedding(num_items, 1)
        self.dropout = nn.Dropout(drop_ratio)

    def _init_weights(self):
        """初始化嵌入层和线性层权重"""
        # 初始化嵌入层权重为正态分布
        for embedding in [self.P, self.Q, self.Q_prime, self.b]:
            nn.init.normal_(embedding.weight, mean=0.0, std=0.01)

        # 初始化全连接层权重
        for module in self.fc.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        # 初始化卷积层权重
        for conv in [self.conv_v] + list(self.conv_h):
            nn.init.xavier_uniform_(conv.weight)
            if conv.bias is not None:
                nn.init.constant_(conv.bias, 0.0)

    def forward(self, user_id, seq, item_id):
        # item_embs = np.expand_dims(self.Q(seq), 1)
        # 批量的 序列商品特征(batch_size,channel=1,L,k) （4096,1,5,10)
        item_embs = torch.unsqueeze(self.Q(seq), 1)
        # 用户特征(batch_size,k) (4096,10)
        user_emb = self.P(user_id)
        out, out_h, out_v, out_hs = None, None, None, []
        # 垂直的长期用户兴趣特征
        if self.d_v:
            # (batch size, d_v, 1, k)(4096,4,1,10)
            out_v = self.conv_v(item_embs)
            # (batch size, d_v*k)(4096,40)
            out_v = out_v.reshape(out_v.shape[0], self.fc1_dim_v)
        # 水平的长期用户兴趣特征
        if self.d_h:
            for conv, maxp in zip(self.conv_h, self.max_pool):
                # (batch size, d_h, L - h + 1, 1)
                c = conv(item_embs)
                # (batch size, d_h, L - h + 1)
                conv_out = torch.squeeze(F.relu(c), axis=3)
                # (batch size, d_h, 1)
                t = maxp(conv_out)
                # (batch size, d_h)
                pool_out = torch.squeeze(t, axis=2)
                out_hs.append(pool_out)
            # out_h = np.concatenate(out_hs, axis=1)
            # batch_size, d_h * L
            out_h = torch.cat(out_hs, axis=1)
        # out = np.concatenate([out_v, out_h], axis=1)
        # batch_size, d_v*k + d_h*L
        out = torch.cat([out_v, out_h], axis=1)
        # batch_size, k
        z = self.fc(self.dropout(out))
        # batch_size, 2k
        x = torch.cat([z, user_emb], axis=1)
        # batch_size,2k
        q_prime_i = torch.squeeze(self.Q_prime(item_id))
        # batch_size,1
        b = torch.squeeze(self.b(item_id))
        res = (x * q_prime_i).sum(1) + b
        return res


# 总结一些输入原始样本是（user_id, item_id）的数据集
# 目标是 user_id，item_id_1,...item_id_L -> item_id_label 这样的最终样本
# 现将样本 基于user_id进行group by，然后对每个user_id的样本进行滑动窗口，生成样本。（这里假设排序已经根据timestamp完成）
# 这个代码实现的有点复杂，实际就是这么一回事
class SeqDataset(Dataset):
    def __init__(self, user_ids, item_ids, L, num_users, num_items,
                 candidates):
        # user_ids 样本中所有的用户id，未去重  item_ids 样本中所有的物品id，未去重
        # candidates = (user_id, [item_id1, item_id2,...])，基于user_id的group by
        user_ids, item_ids = np.array(user_ids), np.array(item_ids)
        # 返回user_ids排序后的索引,这个排序思路很奇妙。为样本先分配索引，然后索引排序（排序方式是索引对应的user_id数值排序）
        sort_idx = np.array(sorted(range(len(user_ids)), key=lambda k: user_ids[k]))
        # sort_idx = np.array(sorted(user_ids, key=lambda k: k)) #返回排序后的user_ids,这个写法是不对的

        # 重排user_ids后，改变样本user_ids和item_ids的顺序，使得相同user_id的样本在一起
        u_ids, i_ids = user_ids[sort_idx], item_ids[sort_idx]
        # temp, u_ids, self.cand = {}, u_ids.asnumpy(), candidates
        # temp, u_ids, self.cand = {}, np.array(u_ids), candidates
        temp, self.cand = {}, candidates

        self.all_items = set([i for i in range(num_items)])
        # 把相同的user_id的样本收集起来
        [temp.setdefault(u_ids[i], []).append(i) for i, _ in enumerate(u_ids)]
        # temp是 list，里面是元祖，(user_id, [样本中该用户的所有item_id的样本索引]) userid从小到大排序，确保同一个userid的样本在一起
        temp = sorted(temp.items(), key=lambda x: x[0])
        u_ids = np.array([i[0] for i in temp])
        # temp list里面元祖的第二个元素是每个用户的所有样本索引，取第二列的第一个，代表获取每个用户的第一个样本（起始样本）的索引，
        # 可以将idx理解为不同user_id样本的分割点
        idx = np.array([i[1][0] for i in temp])
        # 如果一个用户有c个交互记录， 则该用户可以产生 max(c - L, 1) 个训练样本
        self.ns = ns = int(sum([c - L if c >= L + 1 else 1 for c
                                in np.array([len(i[1]) for i in temp])]))
        # 处理后的样本
        self.seq_items = np.zeros((ns, L), dtype='int32')
        self.seq_users = np.zeros(ns, dtype='int32')
        # 存储label
        self.seq_tgt = np.zeros((ns, 1), dtype='int32')
        self.test_seq = np.zeros((num_users, L), dtype='int32')
        test_users, _uid = np.empty(num_users), None
        for i, (uid, i_seq) in enumerate(self._seq(u_ids, i_ids, idx, L + 1)):
            if uid != _uid:
                self.test_seq[uid][:] = i_seq[-L:]
                test_users[uid], _uid = uid, uid
            self.seq_tgt[i][:] = i_seq[-1:]
            self.seq_items[i][:], self.seq_users[i] = i_seq[:L], uid

    # tensor 是一个user下的所有交互的物品list
    # window_size 是窗口大小是L+1，一个是数据，一个是label
    # step_size 步长，默认是1，就是移动一个位置为一个样本
    def _win(self, tensor, window_size, step_size=1):
        if len(tensor) - window_size >= 0:
            for i in range(len(tensor), 0, - step_size):
                if i - window_size >= 0:
                    yield tensor[i - window_size:i]
                else:
                    break
        else:
            yield tensor

    # u_ids: 排序后的所有用户id
    # i_ids: 排序后的所有物品id
    # idx: 每个用户的第一个样本在排序后样本中的索引,基于user_id来分割所有的样本，每个user_id的样本都是连续的
    def _seq(self, u_ids, i_ids, idx, max_len):
        for i in range(len(idx)):
            stop_idx = None if i >= len(idx) - 1 else int(idx[i + 1])
            for s in self._win(i_ids[int(idx[i]):stop_idx], max_len):
                yield int(u_ids[i]), s

    def __len__(self):
        return self.ns

    def __getitem__(self, idx):
        neg = list(self.all_items - set(self.cand[int(self.seq_users[idx])]))
        i = random.randint(0, len(neg) - 1)
        return (self.seq_users[idx], self.seq_items[idx], self.seq_tgt[idx],
                neg[i])


TARGET_NUM, L, batch_size = 1, 5, 4096
df, num_users, num_items = p21_2.read_data_ml100k()
# train_date = (user_id,item_id,rating,time) time从小到大排序。  test_data 一般留最后一个时间的数据
train_data, test_data = p21_2.split_data_ml100k(df, num_users, num_items,
                                                'seq-aware')
# candidates = (user_id, [item_id1, item_id2,...])
users_train, items_train, ratings_train, candidates = p21_2.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
# test_iter = (user_id, [item_id]) list只有一个item_id需要测试，测试集的 label
_, _, _, test_iter = p21_2.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_seq_data = SeqDataset(users_train, items_train, L, num_users,
                            num_items, candidates)
train_iter = torch.utils.data.DataLoader(train_seq_data, batch_size, True,
                                         drop_last=True,
                                         num_workers=0)
# 测试集的 数据，序列
test_seq_iter = train_seq_data.test_seq
train_seq_data[0]

devices = d2l.try_all_gpus()
net = Caser(10, num_users, num_items, L)
net._init_weights()
# net.initialize(ctx=devices, force_reinit=True, init=mx.init.Normal(0.01))

lr, num_epochs, wd, optimizer = 0.04, 8, 1e-5, 'adam'
loss = p21_5.BPRLoss()
# trainer = gluon.Trainer(net.collect_params(), optimizer,
#                         {"learning_rate": lr, 'wd': wd})
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

# Running takes > 1h (pending fix from MXNet)
p21_6_for_217.train_ranking(net, train_iter, test_iter, loss, trainer, test_seq_iter, num_users, num_items, num_epochs,
                            devices,
                            p21_6_for_217.evaluate_ranking, candidates, eval_step=1)

d2l.plt.show()