import os

import torch
from d2l.torch import d2l
from torch.utils.data import Dataset, DataLoader


d2l.DATA_HUB['aclImdb'] = (
    'http://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz',
    '01ada507287d82875905620988597833ad4e0903')

data_dir = d2l.download_extract('aclImdb', 'aclImdb')

#@save
def read_imdb(data_dir, is_train):
    """读取IMDb评论数据集文本序列和标签"""
    data, labels = [], []
    for label in ('pos', 'neg'):
        folder_name = os.path.join(data_dir, 'train' if is_train else 'test',
                                   label)
        for file in os.listdir(folder_name):
            with open(os.path.join(folder_name, file), 'rb') as f:
                review = f.read().decode('utf-8').replace('\n', '')
                data.append(review)
                labels.append(1 if label == 'pos' else 0)
    return data, labels

train_data = read_imdb(data_dir, is_train=True)
print('训练集数目：', len(train_data[0]))
for x, y in zip(train_data[0][:3], train_data[1][:3]):
    print('标签：', y, 'review:', x[0:60])


train_tokens = d2l.tokenize(train_data[0], token='word')
vocab = d2l.Vocab(train_tokens, min_freq=5, reserved_tokens=['<pad>'])
num_steps = 500  # 序列长度

# 1. 定义数据集类（实现惰性处理）
class TextDataset(Dataset):
    def __init__(self, tokens, labels, vocab, num_steps):
        self.tokens = tokens  # 原始token列表
        self.labels = labels  # 标签
        self.vocab = vocab  # 词汇表
        self.num_steps = num_steps  # 序列长度

    def __len__(self):
        return len(self.tokens)  # 返回样本总数

    def __getitem__(self, idx):
        # 只在获取第idx个样本时才进行预处理
        line = self.tokens[idx]
        # 转换为索引 + 截断/填充（仅处理当前样本）
        processed = d2l.truncate_pad(self.vocab[line], self.num_steps, self.vocab['<pad>'])
        return torch.tensor(processed), torch.tensor(self.labels[idx])


# 2. 创建数据集实例
dataset = TextDataset(
    tokens=train_tokens,
    labels=train_data[1],
    vocab=vocab,
    num_steps=num_steps
)

# 3. 创建数据加载器（迭代器），指定批次大小和是否打乱
train_iter = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4  # 多进程加载（加速）
)