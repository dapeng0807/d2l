from d2l import torch as d2l
import torch
from torch import nn
import numpy as np

# 假设p21_2模块已正确加载数据
from dapengtest1 import p21_2


# ====================== 1. 模型定义 ======================
class AutoRec(nn.Module):
    def __init__(self, input_size, num_hidden, dropout=0.05, activation='relu'):
        super(AutoRec, self).__init__()
        self.encoder = nn.Linear(input_size, num_hidden)
        self.activation = nn.ReLU() if activation == 'relu' else nn.Sigmoid()
        self.decoder = nn.Linear(num_hidden, input_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(self.activation(self.encoder(input)))
        pred = self.decoder(hidden)
        mask = torch.sign(input)
        if self.training:
            return pred * mask, mask  # 训练返回掩码后预测+掩码
        else:
            return pred, mask  # 推理返回完整预测+掩码


# ====================== 2. 评估器 ======================
def evaluator(network, inter_matrix, test_data, devices):
    network.eval()
    with torch.no_grad():
        inter_tensor = torch.tensor(inter_matrix, dtype=torch.float32).to(devices[0])
        scores, _ = network(inter_tensor)  # 推理模式返回完整预测
        scores = scores.cpu().numpy()
    # 仅计算有评分位置的RMSE
    mask = np.sign(test_data)
    rmse = np.sqrt(np.sum(np.square(test_data - scores * mask)) / np.sum(mask))
    return float(rmse)


# ====================== 3. 训练函数 ======================
def train_recsys_rating(net, train_tensor, test_tensor, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None, **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    train_iter = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(train_tensor),
        shuffle=True, batch_size=kwargs['batch_size']
    )
    test_data_np = test_tensor.cpu().numpy()

    # 早停参数
    best_rmse = float('inf')
    patience = 5
    patience_counter = 0

    for epoch in range(num_epochs):
        net.train()
        total_loss = 0.0
        total_batches = 0
        timer.start()

        for batch in train_iter:
            v = batch[0].to(devices[0])
            trainer.zero_grad()
            preds, mask = net(v)

            # 仅计算有效评分的损失并归一化
            ls = loss(preds, v * mask)
            ls = ls / torch.sum(mask)   #* mask.numel() if torch.sum(mask) > 0 else ls
            ls.backward()
            trainer.step()

            total_loss += ls.item()
            total_batches += 1

        timer.stop()
        avg_train_loss = total_loss / total_batches

        # 评估测试集
        test_rmse = evaluator(net, kwargs['inter_mat'], test_data_np, devices)
        animator.add(epoch + 1, (avg_train_loss, test_rmse))

        # 早停与最优模型保存
        if test_rmse < best_rmse:
            best_rmse = test_rmse
            patience_counter = 0
            torch.save(net.state_dict(), 'autorec_best.pth')
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f'Early stopping at epoch {epoch + 1}, Best Test RMSE: {best_rmse:.4f}')
                break

        print(
            f'Epoch {epoch + 1:3d} | Train Loss {avg_train_loss:.4f} | Test RMSE {test_rmse:.4f} | Time {timer.avg():.2f}s')

    # 加载最优模型
    net.load_state_dict(torch.load('autorec_best.pth'))
    final_rmse = evaluator(net, kwargs['inter_mat'], test_data_np, devices)
    print(f'\nFinal Best Test RMSE: {final_rmse:.4f}')
    print(f'Total Throughput: {train_tensor.numel() * num_epochs / timer.sum():.1f} elements/sec on {devices}')


# ====================== 4. 主流程 ======================
if __name__ == '__main__':
    # 超参数配置
    config = {
        'num_hidden': 500,
        'dropout': 0.1,
        'activation': 'relu',
        'lr': 0.001,
        'weight_decay': 1e-5,
        'num_epochs': 50,
        'batch_size': 1024
    }

    # 设备
    devices = d2l.try_all_gpus()

    # 加载数据
    df, num_users, num_items = p21_2.read_data_ml100k()
    train_data, test_data = p21_2.split_data_ml100k(df, num_users, num_items)
    _, _, _, train_inter_mat = p21_2.load_data_ml100k(train_data, num_users, num_items)
    _, _, _, test_inter_mat = p21_2.load_data_ml100k(test_data, num_users, num_items)

    # 评分归一化（1-5 → 0-1）
    train_inter_mat = train_inter_mat / 5.0
    test_inter_mat = test_inter_mat / 5.0

    # 转换为tensor
    train_tensor = torch.tensor(train_inter_mat, dtype=torch.float32)
    test_tensor = torch.tensor(test_inter_mat, dtype=torch.float32)

    # 初始化模型
    net = AutoRec(
        input_size=num_users,  # 943（Item-based AutoRec输入维度）
        num_hidden=config['num_hidden'],
        dropout=config['dropout'],
        activation=config['activation']
    ).to(devices[0])

    # 初始化优化器和损失
    loss = nn.MSELoss(reduction='sum')  # 用sum便于手动归一化
    trainer = torch.optim.Adam(net.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])

    # 训练
    train_recsys_rating(
        net, train_tensor, test_tensor, loss, trainer, config['num_epochs'],
        devices, evaluator,
        inter_mat=test_inter_mat,
        batch_size=config['batch_size']
    )

    d2l.plt.show()