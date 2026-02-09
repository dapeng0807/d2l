import torch
import numpy as np
import os


class EarlyStopping:
    def __init__(
            self,
            loss_delta: float = 0.01,  # loss下降的基本值
            acc_delta: float = 0.005,  # 准确率提升基准值
            patience: int = 16  #允许重试几次
    ):
        self.loss_delta = loss_delta
        self.acc_delta = acc_delta
        self.patience = patience
        self.loss = float('inf')
        self.acc = 0
        self.count = 0

    # 返回是否要停止训练
    def step(self, current_loss: float, current_acc: float) -> bool:
        p = False
        # 如果loss下降很小,绝对值下降很小， 或者按比例下降很小
        if (self.loss - current_loss < self.loss_delta) and (1 - current_loss / self.loss) < self.loss_delta:
            self.count = self.count + 1
            p = True
        else:
            # 只要有一次loss 下降了，则重新统计
            self.count = 0

        # 如果精度变化小，则加1
        if self.acc != 0 and (current_acc - self.acc < self.acc_delta) and (
                current_acc / self.acc - 1) < self.acc_delta:
            self.count = self.count + 1
            p = True
        else:
            self.count = 0
        if p and self.count  > self.patience * 0.7:
            print("该轮次 loss下降过小，count=", self.count)

        # 记录最小的loss。 因为loss再波动，不能记录上一次的
        if current_loss < self.loss:
            self.loss = current_loss

        if current_acc > self.acc:
            self.acc = current_acc

        if self.count > self.patience:
            return True
        return False

# e = EarlyStopping()
# print(e.step(0.2940850975421759, 0.8991386217948718))
# print(e.step(0.3088697407490168 , 0.8926682692307693))
# print(e.step(0.3135485710623937, 0.8903846153846153))
# print(e.step(0.781122384315882, 0.7215544871794872))
# print(e.step(0.7121553268952248, 0.7498798076923077))
# print(e.step(0.543231514784006, 0.8096554487179487))
# print(e.step(0.5160931843977709, 0.8203926282051283))
# print(e.step(0.43783189325760574, 0.8469150641025641))
# print(e.step(0.34358772547581257, 0.8804487179487179))
# print(e.step(0.34358772547581257, 0.8804487179487179))
# print(e.step(0.34358772547581257, 0.8804487179487179))
# print(e.step(0.34358772547581257, 0.8804487179487179))
# print(e.step(0.34358772547581257, 0.8804487179487179))
# print(e.step(0.34358772547581257, 0.8804487179487179))
