import numpy as np
import torch
from scipy import stats
from torch import nn
from d2l import torch as d2l


class HPOTrainer(d2l.Trainer):  #@save
    def validation_error(self):
        self.model.eval()
        accuracy = 0
        val_batch_idx = 0
        for batch in self.val_dataloader:
            with torch.no_grad():
                # 从 batch 中准备输入样本 x 和标签 y
                x, y = self.prepare_batch(batch)
                y_hat = self.model(x)
                accuracy += self.model.accuracy(y_hat, y)
            val_batch_idx += 1
        return 1 - accuracy / val_batch_idx


# 定义超参数优化的目标函数，输入lr，输出验证误差
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    # 创建一个超参数优化训练器实例，设置最大训练轮次
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    # 加载 FashionMNIST 数据集，设置批处理大小为16
    data = d2l.FashionMNIST(batch_size=16)
    # 初始化 Softmax 回归模型，设置输出类别数为10（对应FashionMNIST的10个类别），学习率为之前提取的值
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    # 使用指定的模型和数据进行训练
    trainer.fit(model=model, data=data)
    # 返回验证误差作为超参数优化的目标值
    return trainer.validation_error().detach().numpy()


if __name__ == '__main__':
    config_space = {"learning_rate": stats.loguniform(1e-4, 1)}

    errors, values = [], []
    num_iterations = 5

    for i in range(num_iterations):
        # 从 config_space 中获取 learning_rate 分布，并调用 rvs() 方法随机采样一个学习率值
        learning_rate = config_space["learning_rate"].rvs()
        print(f"Trial {i}: learning_rate = {learning_rate}")
        y = hpo_objective_softmax_classification({"learning_rate": learning_rate})
        print(f"    validation_error = {y}")
        values.append(learning_rate)
        errors.append(y)

    best_idx = np.argmin(errors)
    print(f"optimal learning rate = {values[best_idx]}")
    d2l.plt.show()
