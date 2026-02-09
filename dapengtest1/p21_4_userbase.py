from d2l import torch as d2l
import torch
from torch import nn
import numpy as np

from dapengtest1 import p21_2


class AutoRec(nn.Module):
    def __init__(self, input_size, num_hidden, dropout=0.05):
        super(AutoRec, self).__init__()

        self.encoder = nn.Linear(input_size, num_hidden)
        self.sigmoid = nn.Sigmoid()
        self.decoder = nn.Linear(num_hidden, input_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(self.sigmoid(self.encoder(input)))
        pred = self.decoder(hidden)
        if self.training:  # Mask the gradient during training
            # 正对大矩阵，输出推理预测的结果。 推理未触及的部分仍然是0
            return pred * torch.sign(input)
        else:
            return pred


def evaluator(network, inter_matrix, test_data, devices):
    network.eval()
    scores = []
    with torch.no_grad():
        for values in inter_matrix:
            scores.append(network(values[0].to(devices[0])).cpu().numpy())

    recons = np.array([item for sublist in scores for item in sublist])
    # Calculate the test RMSE
    # np.sign(test_data) * recons) 模型推理的评分结果，未推理部分是0
    # np.sum(np.sign(test_data) 求均值只看推理的数量，不是所有
    rmse = np.sqrt(np.sum(np.square(test_data - np.sign(test_data) * recons))
                   / np.sum(np.sign(test_data)))
    return float(rmse)


def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 5],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        net.train()
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            trainer.zero_grad()
            timer.start()
            v = values[0].to(devices[0])
            preds = net(v)

            ls = loss(preds, v) # 这里 loss 应该定义为 nn.MSELoss(reduction='none')
            masked_loss = ls * torch.sign(v)  # 只保留有评分位置的损失
            ls = torch.sum(masked_loss) / torch.sum(torch.sign(v))  # 手动求平均

            ls.backward()

            l += ls.cpu().detach().numpy()
            # 执行优化器步骤，更新模型参数
            # trainer.step(values[0].shape[0])
            trainer.step()

            # metric.add(l, values[0].shape[0], values[0].numel())
            metric.add(l, values[0].shape[0], torch.sum(torch.sign(values[0])))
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
# Load the MovieLens 100K dataset，返回dataframe
df, num_users, num_items = p21_2.read_data_ml100k()
# 拆分训练集与测试集
train_data, test_data = p21_2.split_data_ml100k(df, num_users, num_items)

# 返回数组形式的交互矩阵
_, _, _, train_inter_mat = p21_2.load_data_ml100k(train_data, num_users, num_items)
_, _, _, test_inter_mat = p21_2.load_data_ml100k(test_data, num_users, num_items)


# 构造dataset与dataloader
train_set = torch.utils.data.TensorDataset(torch.tensor(train_inter_mat, dtype=torch.float32))
test_set = torch.utils.data.TensorDataset(torch.tensor(test_inter_mat, dtype=torch.float32))

train_iter = torch.utils.data.DataLoader(train_set, shuffle=True, batch_size=1024)
test_iter = torch.utils.data.DataLoader(test_set, batch_size=1024)

net = AutoRec(num_users, 500 )
net.to(devices[0])
loss = nn.MSELoss(reduction='none')


def init_weights(m):
    if type(m) in (nn.Linear, nn.LazyLinear):
        torch.nn.init.normal_(m.weight, std=0.01)
        if m.bias is not None:
            torch.nn.init.zeros_(m.bias)


net.apply(init_weights)

lr, num_epochs, wd, optimizer = 0.002, 25, 1e-5, 'adam'

trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                    devices, evaluator, inter_mat=test_inter_mat)

d2l.plt.show()
