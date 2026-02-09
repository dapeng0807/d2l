# import mxnet as mx
# from mxnet import autograd, gluon, np, npx
# from mxnet.gluon import nn
# from d2l import mxnet as d2l
import math

from d2l import torch as d2l
import torch
from sklearn.metrics import mean_squared_error
from torch import nn
import numpy as np

from dapengtest1 import p21_2


#
#
#
# npx.set_np()


class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, **kwargs):
        super(MF, self).__init__(**kwargs)
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, user_id, item_id):
        # 某个用户的向量
        P_u = self.P(user_id)
        # 某个item的向量
        Q_i = self.Q(item_id)
        # 用户偏置
        b_u = self.user_bias(user_id)
        # 物品偏置
        b_i = self.item_bias(item_id)
        # outputs = (P_u * Q_i).sum(axis=1) + np.squeeze(b_u) + np.squeeze(b_i)
        outputs = (P_u * Q_i).sum() + np.squeeze(b_u) + np.squeeze(b_i)
        return outputs.flatten()


def evaluator2(net, test_iter, devices):
    rmse = d2l.RMSE()  # Get the RMSE
    rmse_list = []
    for idx, (users, items, ratings) in enumerate(test_iter):
        u = torch.utils.data.dataloader.default_collate(users)
        i = torch.utils.data.dataloader.default_collate(items)
        # 真实的评分值
        r_ui = torch.utils.data.dataloader.default_collate(ratings)
        #对每个用户物品对进行预测
        r_hat = [net(u, i) for u, i in zip(u, i)]
        #计算RMSE，传入真实的评分值 与 预测的评分值
        rmse.update(labels=r_ui, preds=r_hat)
        #记录RMSE
        rmse_list.append(rmse.get()[1])
    return float(np.mean(np.array(rmse_list)))


def evaluator(net, test_iter, devices):
    rmse_list = []
    device = next(net.parameters()).device

    for idx, (users, items, ratings) in enumerate(test_iter):
        # 确保数据在正确的设备上并且是浮点型
        u = users.to(device)
        i = items.to(device)
        r_ui = ratings.to(device)
        # 进行预测
        r_hat = net(u, i)
        # 计算 RMSE
        mse = mean_squared_error(r_ui.cpu().detach().numpy(), r_hat.detach().cpu().numpy())
        rmse = math.sqrt(mse)
        rmse_list.append(rmse)

    return float(np.mean(np.array(rmse_list)))


#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 5],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            trainer.zero_grad()
            timer.start()
            input_data = []
            # 标准的python写法，确保values是一个list
            values = values if isinstance(values, list) else [values]
            for v in values:
                # input_data.append(torch.utils.data.dataloader.default_collate(v))
                input_data.append(v.to(devices[0]))
            # 分离特征数据和标签数据？
            train_feat = input_data[:-1] if len(values) > 1 else input_data
            train_label = input_data[-1]

            # 确保标签也是浮点型
            if train_label.dtype != torch.float32:
                train_label = train_label.float()

            # with torch.autograd.record():
            preds = [net(*t) for t in zip(*train_feat)]
            preds_tensor = torch.cat(preds)
            # ls = [loss(p, s) for p, s in zip(preds, train_label)]
            ls = [loss(preds_tensor, train_label)]
            # 对每个损失进行反向传播
            [l.backward() for l in ls]
            # 累计平均损失
            l += sum([l.cpu().detach().numpy() for l in ls]).mean() / len(devices)
            # 执行优化器步骤，更新模型参数
            # trainer.step(values[0].shape[0])
            trainer.step()
            metric.add(l, values[0].shape[0], values[0].numel())
            timer.stop()
        # 根据是否有额外参数决定如何调用评估器
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  devices)
        else:
            test_rmse = evaluator(net, test_iter, devices)
        # 计算平均训练损失
        train_l = l / (i + 1)
        print(f'epoch {epoch + 1}, train loss {train_l:.3f}, test RMSE {test_rmse:.3f}')
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')


devices = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = p21_2.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
# net.initialize(ctx=devices, force_reinit=True, init=mx.init.Normal(0.01))
net.to(devices[0])
lr, num_epochs, wd, optimizer = 0.002, 20, 1e-5, 'adam'
loss = nn.MSELoss()
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                    devices, evaluator)

d2l.plt.show()

# 将最后几行修改为：
scores = net(torch.tensor([20], dtype=torch.long, device=devices[0]),
             torch.tensor([30], dtype=torch.long, device=devices[0]))
print(scores)
