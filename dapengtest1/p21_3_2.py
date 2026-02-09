import math
from d2l import torch as d2l
import torch
from sklearn.metrics import mean_squared_error
from torch import nn
import numpy as np
from dapengtest1 import p21_2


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
        outputs = torch.sum(P_u * Q_i, axis=1) + np.squeeze(b_u) + np.squeeze(b_i)
        return outputs.flatten()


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
            preds = net(values[0].to(devices[0]), values[1].to(devices[0]))
            train_label = values[-1].to(devices[0])

            # 确保标签也是浮点型
            if train_label.dtype != torch.float32:
                train_label = train_label.float()

            ls = loss(preds, train_label)
            ls.backward()

            l += ls.cpu().detach().numpy()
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


if __name__ == '__main__':
    devices = d2l.try_all_gpus()
    num_users, num_items, train_iter, test_iter = p21_2.split_and_load_ml100k(
        test_ratio=0.1, batch_size=512)
    net = MF(30, num_users, num_items)
    # net.initialize(ctx=devices, force_reinit=True, init=mx.init.Normal(0.01))
    net.to(devices[0])


    # 定义权重初始化函数
    def init_weights(m):
        if isinstance(m, (nn.Embedding, nn.Linear)):
            torch.nn.init.normal_(m.weight, std=0.01)
            if hasattr(m, 'bias') and m.bias is not None:
                torch.nn.init.zeros_(m.bias)


    # 应用初始化函数
    net.apply(init_weights)

    lr, num_epochs, wd, optimizer = 0.002, 50, 1e-5, 'adam'
    loss = nn.MSELoss()
    trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices, evaluator)

    d2l.plt.show()

    # 将最后几行修改为：
    scores = net(torch.tensor([20], dtype=torch.long, device=devices[0]),
                 torch.tensor([30], dtype=torch.long, device=devices[0]))
    print(scores)
