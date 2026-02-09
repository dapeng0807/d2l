from d2l import torch as d2l
import torch
from torch import nn
import numpy as np


#@save
class BPRLoss(nn.Module):
    def __init__(self, weight=None, batch_axis=0, **kwargs):
        # super(BPRLoss, self).__init__(weight=None, batch_axis=0, **kwargs)
        super(BPRLoss, self).__init__(**kwargs)

    def forward(self, positive, negative):
        distances = positive - negative
        # 这里少了ln p(θ)这个loss，PyTorch 中很少直接把正则项写在 Loss 函数里，
        # 而是通过「优化器添加权重衰减（weight decay）」实现，这样更高效、更符合框架设计习惯
        loss = -torch.log(torch.sigmoid(distances)).sum(dim= 0, keepdims=True)
        return loss


#@save
class HingeLossbRec(nn.Module):
    def __init__(self, weight=None, batch_axis=0, **kwargs):
        # super(HingeLossbRec, self).__init__(weight=None, batch_axis=0,
        #                                     **kwargs)
        super(HingeLossbRec, self).__init__(**kwargs)

    def forward(self, positive, negative, margin=1):
        distances = positive - negative
        # loss = np.sum(np.maximum(- distances + margin, 0))
        loss = torch.sum(torch.maximum(- distances + margin, torch.tensor(0.0)))
        # ,device=distances.device
        return loss
