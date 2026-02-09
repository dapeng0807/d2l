import hashlib
import os
import random

from d2l import torch as d2l
import torch
from torch import nn
import numpy as np
from torch.utils.data import Dataset
import torch.nn.functional as F
from collections import defaultdict

#@save

d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip', 'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')


#@save

# 读取 CTR 任务的文本格式数据集，解析每行的标签和特征；
# 统计特征值出现频次，过滤低频特征值（低于阈值的特征值视为无效）；
# 为每个有效特征值分配唯一索引（特征编码）；若低频或缺失则分配对应的默认索引；
# 这是一种编码方式， 类似于tokenization
class CTRDataset(Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        # 作用: 统计数据集中每个特征字段中各个特征值的出现频次
        # 结构: 嵌套字典，{字段索引: {特征值: 出现次数}}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        # 在feat_cnts 保留出现次数大于等于min_threshold的特征值，返回{字段索引: {特征值}}
        self.feat_mapper, self.defaults = feat_mapper, defaults
        # 记录每个特征字段的 “编码维度”（有效特征值数量 + 1，+1 是为缺失 / 低频值留的默认索引）。
        self.field_dims = np.zeros(self.NUM_FEATS, dtype=np.int64)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                label = np.float32([0, 0])
                label[int(values[0])] = 1
                instance['y'] = [np.float32(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1
                    instance.setdefault('x', []).append(values[i])
                # 记录所有的样本，每个样本里面x是特征值列表，y是标签值
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            # {字段索引: {特征值: 出现次数}}  保留出现次数大于等于min_threshold的特征值，返回{字段索引: {特征值}}
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()}
            # 返回 {字段索引: {特征值: 索引}}，给每个字段的每个特征值分配从0开始的索引，但目的是要所有的索引都唯一，所以后面要算偏移量
            # 不太明白的是，如果简单的写代码，做一个计数器就行了，为什么要这么麻烦
            self.feat_mapper = {i: {feat_v: idx for idx, feat_v in enumerate(feat_values)}
                                for i, feat_values in feat_mapper.items()}
            # 默认索引值为该字段特征值的总数，也会后续做偏移量使用
            self.defaults = {i: len(feat_values) for i, feat_values in feat_mapper.items()}
        for i, fm in self.feat_mapper.items():
            # 每个字段的维度的 大于阈值的特征值个数+1
            self.field_dims[i - 1] = len(fm) + 1
        # np.cumsum是累加和，计算每个字段的偏移量。每个字段的偏移量是前面所有字段维度累和
        # 去除最后一个元素，因为最后一个字段的"起始位置"不需要（它后面没有其他字段）
        self.offsets = np.array((0, *np.cumsum(self.field_dims)[:-1]))

    def __len__(self):
        return self.count

    def __getitem__(self, idx):
        # 低频 / 缺失值处理：如果某个特征值不在feat_mapper中，就用defaults对应的索引替代
        feat = np.array([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                         for i, v in enumerate(self.data[idx]['x'])])
        # feat = []
        # for i, v in enumerate(self.data[idx]['x']):
        #     feat.append(self.feat_mapper[i + 1].get(v, self.defaults[i + 1]))

        return feat + self.offsets, self.data[idx]['y']


train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
print(train_data[0])