import random

from d2l import torch as d2l
import torch
from torch import nn
import numpy as np
from torch.utils.data import Dataset

from dapengtest1 import p21_2, p21_5


class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens,
                 **kwargs):
        super(NeuMF, self).__init__(**kwargs)
        # GMF中的user
        self.P = nn.Embedding(num_users, num_factors)
        # GMF中的 item
        self.Q = nn.Embedding(num_items, num_factors)
        # MLP中的user
        self.U = nn.Embedding(num_users, num_factors)
        # MLP中的item
        self.V = nn.Embedding(num_items, num_factors)
        self.mlp = nn.Sequential()

        # 初始输入是MLP的user和item的拼接，2 * num_factors
        input_dim = 2 * num_factors  # MLP输入：用户+物品嵌入拼接（维度2*num_factors）

        for idx, num_hiddens in enumerate(nums_hiddens):
            # self.mlp.add(nn.Dense(num_hiddens, activation='relu', use_bias=True))
            self.mlp.add_module(f"mlp_linear_{idx}", nn.Linear(input_dim, num_hiddens))
            self.mlp.add_module(f"mlp_relu_{idx}", nn.ReLU())
            input_dim = num_hiddens  # 下一个隐藏层的输入维度是当前隐藏层的输出维度

        # self.prediction_layer = nn.Dense(1, activation='sigmoid', use_bias=False)
        self.prediction_layer = nn.Sequential(
            # GMF的输出与MLP的输出拼接
            nn.Linear(num_factors + input_dim, 1),
            nn.Sigmoid()
        )

    def _init_weights(self):
        """初始化嵌入层和线性层权重"""
        for embedding in [self.P, self.Q, self.U, self.V]:
            nn.init.normal_(embedding.weight, mean=0.0, std=0.01)
        # 初始化MLP和输出层线性权重
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
        for m in self.prediction_layer.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        # * 代表对应元素相乘
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(torch.cat([p_mlp, q_mlp], dim=1))
        con_res = torch.cat([gmf, mlp], dim=1)
        return self.prediction_layer(con_res)

    # TODO
    def predict_pair(self, user_id, pos_item_id, neg_item_id):
        """
        适配排序任务（如BPR/Hinge Loss）：计算正/负物品的预测差
        :return: 正样本概率 - 负样本概率，形状[batch_size]
        """
        pos_pred = self.forward(user_id, pos_item_id).squeeze(dim=1)  # [batch_size]
        neg_pred = self.forward(user_id, neg_item_id).squeeze(dim=1)  # [batch_size]
        return pos_pred - neg_pred


# 用户喜欢的物品 一定大于  未交互的物品（可能是喜欢的，可能是不喜欢的）
class PRDataset(Dataset):
    def __init__(self, users, items, candidates, num_items):
        self.users = users
        self.items = items
        # 用户交互做的物品list
        self.cand = candidates
        self.all = set([i for i in range(num_items)])

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        # 得到用户没有交互过的物品
        neg_items = list(self.all - set(self.cand[int(self.users[idx])]))
        # 随机取一个负样本
        indices = random.randint(0, len(neg_items) - 1)
        # 返回某个用户id，用户交互过的物品，未交互的物品
        return self.users[idx], self.items[idx], neg_items[indices]


#@save
# rankedlist: 模型为用户推荐的物品排序列表
# test_matrix: 测试集中用户实际交互的物品列表
def hit_and_auc(rankedlist, test_matrix, k):
    """计算Hit@K和AUC"""
    # 推荐的前k个物品中，命中测试集的物品
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    # 推荐的所有物品中，命中测试集的物品
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    max = len(rankedlist) - 1
    #当前计算方式的含义：
    # hits_all[0][0] 是第一个命中的物品在推荐列表中的索引位置
    # max - hits_all[0][0] 表示第一个命中项距离末尾的距离
    # (max - hits_all[0][0]) / max 将这个距离归一化到 [0,1] 区间
    # 这样当第一个命中项越靠前（索引越小），AUC 值越大，表示推荐效果越好
    # 举例说明：
    # 推荐列表长度为 10 (max = 9)
    # 如果第一个命中项在位置 0：auc = (9-0)/9 = 1.0（最好情况）
    # 如果第一个命中项在位置 4：auc = (9-4)/9 = 0.56
    # 如果第一个命中项在位置 8：auc = (9-8)/9 = 0.11（最差情况）
    # AUC就是看你第一个命中的排名位置 比例（因为排名是从0开始的，0最好所以要 1-结果），若没命中则为0
    auc = 1.0 * (max - hits_all[0][0]) / max if len(hits_all) > 0 else 0
    return len(hits_k), auc


#@save
# test_input: 测试数据输入，label
# seq: 用户行为序列数据，记录用户的历史交互记录，测试集的数据
# candidates: 训练样本的所有数据
# 这个评估函数很有意思的是,评估所有未交互物品,包括测试集的数据,然后看测试集的数据在未交互物品中的排名,通过排名看AUC
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    # all_items = set([i for i in range(num_users)])
    all_items = set([i for i in range(num_items)])

    for u in range(num_users):
        # 某个用户的未交互物品,这里也包含测试集的数据。  目标是看测试集的数据在未交互物品中的排名
        neg_items = list(all_items - set(candidates[int(u)]))
        #
        user_ids, item_ids, x, scores,seqs = [], [], [], [],[]
        [item_ids.append(i) for i in neg_items]
        [user_ids.append(u) for _ in neg_items]
        [seqs.append(seq[u]) for _ in neg_items]

        user_ids_array = np.array(user_ids, dtype=np.int64)
        seqs_array = np.array(seqs, dtype=np.int64)
        labels_array = np.array(item_ids, dtype=np.int64)
        # scores.extend(net(torch.from_numpy(user_ids_array).to(devices[0]),
        #                   torch.from_numpy(seqs_array).to(devices[0]),
        #                   torch.from_numpy(labels_array).to(devices[0])).cpu().detach().numpy())

        test_dataset = torch.utils.data.TensorDataset(torch.from_numpy(user_ids_array),
                                                      torch.from_numpy(seqs_array),
                                                      torch.from_numpy(labels_array))

        test_data_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=1024, shuffle=False, drop_last=False)

        for index, values in enumerate(test_data_loader):
            x = [v.to(devices[0]) for v in values]
            scores.extend(net(*x).cpu().detach().numpy())


        # scores = [item for sublist in scores for item in sublist]
        item_scores = list(zip(item_ids, scores))
        ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
        ranked_items[u] = [r[0] for r in ranked_list[u]]
        temp = hit_and_auc(ranked_items[u], test_input[u], 50)
        hit_rate.append(temp[0])
        auc.append(temp[1])
    return np.mean(np.array(hit_rate)), np.mean(np.array(auc))


#@save
def train_ranking(net, train_iter, test_iter, loss, trainer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    timer, hit_rate, auc = d2l.Timer(), 0, 0
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])

    # 确保模型在正确的设备上
    net = net.to(devices[0] if isinstance(devices, list) else devices)

    for epoch in range(num_epochs):
        metric, l = d2l.Accumulator(3), 0.
        net.train()

        for i, values in enumerate(train_iter):
            input_data = [v.to(devices[0] if isinstance(devices, list) else devices) for v in values]
            # input_data = []
            # for v in values:
            #     input_data.append(gluon.utils.split_and_load(v, devices))
            trainer.zero_grad()
            # 前向传播
            p_pos = net(input_data[0], input_data[1], input_data[2])  # 正样本预测
            p_neg = net(input_data[0], input_data[1], input_data[3])  # 负样本预测
            # 计算损失
            ls = loss(p_pos, p_neg)
            # 反向传播

            ls.backward()
            trainer.step()

            # with autograd.record():
            #     p_pos = [net(*t) for t in zip(*input_data[:-1])]
            #     p_neg = [net(*t) for t in zip(*input_data[:-2],
            #                                   input_data[-1])]
            #     ls = [loss(p, n) for p, n in zip(p_pos, p_neg)]
            # [l.backward(retain_graph=False) for l in ls]
            # l += sum([l.asnumpy() for l in ls]).mean() / len(devices)
            # trainer.step(values[0].shape[0])
            l += ls.item()
            # metric.add(l, values[0].shape[0], values[0].size)
            metric.add(ls.item(), values[0].shape[0], values[0].numel())
            timer.stop()

        net.eval()
        with torch.no_grad():
            if (epoch + 1) % eval_step == 0:
                # test_seq_iter 测试集的数据，test_iter是测试集的label，candidates是训练集的所有数据
                hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                          candidates, num_users, num_items,
                                          devices)
                animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')


if __name__ == '__main__':
    batch_size = 1024
    df, num_users, num_items = p21_2.read_data_ml100k()
    train_data, test_data = p21_2.split_data_ml100k(df, num_users, num_items,
                                                    'seq-aware')
    users_train, items_train, ratings_train, candidates = p21_2.load_data_ml100k(
        train_data, num_users, num_items, feedback="implicit")
    users_test, items_test, ratings_test, test_iter = p21_2.load_data_ml100k(
        test_data, num_users, num_items, feedback="implicit")
    # train_iter = torch.utils.data.DataLoader(
    #     PRDataset(users_train, items_train, candidates, num_items ), batch_size,
    #     True, last_batch="rollover", num_workers=d2l.get_dataloader_workers())
    train_iter = torch.utils.data.DataLoader(
        PRDataset(users_train, items_train, candidates, num_items), batch_size,
        shuffle=True, drop_last=False, num_workers=0)

    devices = d2l.try_all_gpus()
    net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
    # net.initialize(ctx=devices, force_reinit=True, init=mx.init.Normal(0.01))
    net._init_weights()
    # net = net.to(devices[0] if isinstance(devices, list) else devices)

    lr, num_epochs, wd, optimizer = 0.01, 10, 1e-5, 'adam'
    loss = p21_5.BPRLoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    # trainer = gluon.Trainer(net.collect_params(), optimizer,
    #                         {"learning_rate": lr, 'wd': wd})
    train_ranking(net, train_iter, test_iter, loss, optimizer, None, num_users,
                  num_items, num_epochs, devices, evaluate_ranking, candidates)

    d2l.plt.show()
