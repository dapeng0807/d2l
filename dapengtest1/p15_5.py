import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l


def mlp(num_inputs, num_hiddens, flatten):
    net = [nn.Dropout(0.2), nn.Linear(num_inputs, num_hiddens), nn.ReLU()]
    if flatten:
        net.append(nn.Flatten(start_dim=1))
    net.append(nn.Dropout(0.2))
    net.append(nn.Linear(num_hiddens, num_hiddens))
    net.append(nn.ReLU())
    if flatten:
        net.append(nn.Flatten(start_dim=1))
    return nn.Sequential(*net)


class Attend(nn.Module):
    def __init__(self, num_inputs, num_hiddens, **kwargs):
        super(Attend, self).__init__(**kwargs)
        self.f = mlp(num_inputs, num_hiddens, flatten=False)

    def forward(self, A, B):
        # A/B的形状：（批量大小，序列A/B的词元数，embed_size）
        # f_A/f_B的形状：（批量大小，序列A/B的词元数，num_hiddens）
        f_A = self.f(A)
        f_B = self.f(B)
        # e的形状：（批量大小，序列A的词元数，序列B的词元数）
        e = torch.bmm(f_A, f_B.permute(0, 2, 1))
        # beta的形状：（批量大小，序列A的词元数，embed_size），
        # 意味着序列B被软对齐到序列A的每个词元(beta的第1个维度)
        # softmax对e的最后一个维度进行归一化，shape（批量大小，序列A的词元数，序列B的词元数），即序列A对序列B的注意力权重
        beta = torch.bmm(F.softmax(e, dim=-1), B)
        # alpha的形状：（批量大小，序列B的词元数，embed_size），
        # 意味着序列A被软对齐到序列B的每个词元(alpha的第1个维度)
        # 这里面e不是方阵，所以不能直接转置，只能换位 然后在softmax计算
        alpha = torch.bmm(F.softmax(e.permute(0, 2, 1), dim=-1), A)
        return beta, alpha


class Compare(nn.Module):
    def __init__(self, num_inputs, num_hiddens, **kwargs):
        super(Compare, self).__init__(**kwargs)
        self.g = mlp(num_inputs, num_hiddens, flatten=False)

    def forward(self, A, B, beta, alpha):
        # beta的形状：（批量大小，序列A的词元数，embed_size），词嵌入后再做A与B attention的结果（软对齐）
        # A 的形状是 （批量大小，序列A的词元数，embed_size） 词嵌入后的结果
        # 让模型能够同时利用A自身的信息和与B对齐后的信息，比较两者之间的关系。MLP可以学习到复杂的比较特征，比如相似性、差异性等。
        # 之所以叫compare，是因为这一阶段的目标就是“比较”A和B（或B和A）之间的语义关系，为后续判断两句子之间的逻辑关系（蕴涵、矛盾、中性）做准备
        # V_A的形状：（批量大小，序列A的词元数，num_hiddens），
        V_A = self.g(torch.cat([A, beta], dim=2))
        # alpha的形状：（批量大小，序列B的词元数，embed_size），
        # V_B的形状：（批量大小，序列B的词元数，num_hiddens）
        V_B = self.g(torch.cat([B, alpha], dim=2))
        return V_A, V_B


class Aggregate(nn.Module):
    def __init__(self, num_inputs, num_hiddens, num_outputs, **kwargs):
        super(Aggregate, self).__init__(**kwargs)
        self.h = mlp(num_inputs, num_hiddens, flatten=True)
        self.linear = nn.Linear(num_hiddens, num_outputs)

    def forward(self, V_A, V_B):
        # 对两组比较向量分别求和
        # （批量大小，序列A的词元数，num_hiddens) --> （批量大小，num_hiddens）， 这里num_hiddens=200
        V_A = V_A.sum(dim=1)
        V_B = V_B.sum(dim=1)
        # 将两个求和结果的连结送到多层感知机中
        Y_hat = self.linear(self.h(torch.cat([V_A, V_B], dim=1)))
        return Y_hat


class DecomposableAttention(nn.Module):
    def __init__(self, vocab, embed_size, num_hiddens, num_inputs_attend=100,
                 num_inputs_compare=200, num_inputs_agg=400, **kwargs):
        super(DecomposableAttention, self).__init__(**kwargs)
        self.embedding = nn.Embedding(len(vocab), embed_size)
        self.attend = Attend(num_inputs_attend, num_hiddens)
        self.compare = Compare(num_inputs_compare, num_hiddens)
        # 有3种可能的输出：蕴涵、矛盾和中性
        self.aggregate = Aggregate(num_inputs_agg, num_hiddens, num_outputs=3)

    def forward(self, X):
        premises, hypotheses = X
        # 用glove.6b.100d 表示词元
        A = self.embedding(premises)
        B = self.embedding(hypotheses)
        beta, alpha = self.attend(A, B)
        V_A, V_B = self.compare(A, B, beta, alpha)
        Y_hat = self.aggregate(V_A, V_B)
        return Y_hat


batch_size, num_steps = 256, 50
train_iter, test_iter, vocab = d2l.load_data_snli(batch_size, num_steps)

embed_size, num_hiddens, devices = 100, 200, d2l.try_all_gpus()
net = DecomposableAttention(vocab, embed_size, num_hiddens)
glove_embedding = d2l.TokenEmbedding('glove.6b.100d')
embeds = glove_embedding[vocab.idx_to_token]
net.embedding.weight.data.copy_(embeds)
# 测试固定住的效果
# 一般来说，是否微调预训练词向量要根据任务和数据量来选择：
# 数据量较大时，允许微调通常效果更好，因为模型可以根据具体任务调整词向量，提升表现。
# 数据量较小时，固定词向量可以防止过拟合，保持预训练词向量的泛化能力。
# 你的模型后面有多层MLP，理论上即使词向量固定，MLP也能学习到复杂特征。但如果任务和数据分布与预训练词向量有差异，微调会更有优势。
# 实际应用中可以先固定词向量训练，再尝试允许微调，比较验证集效果，选择更优方案。
# 经测试，固定住同样的批次下loss下降会慢很多。但是训练速度会快一些。最终的准确率也会低一些。
# net.embedding.weight.requires_grad_(False)

lr, num_epochs = 0.0005, 10
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction="none")
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs,
               devices)

d2l.plt.show()


#@save
def predict_snli(net, vocab, premise, hypothesis):
    """预测前提和假设之间的逻辑关系"""
    net.eval()
    premise = torch.tensor(vocab[premise], device=d2l.try_gpu())
    hypothesis = torch.tensor(vocab[hypothesis], device=d2l.try_gpu())
    label = torch.argmax(net([premise.reshape((1, -1)),
                              hypothesis.reshape((1, -1))]), dim=1)
    return 'entailment' if label == 0 else 'contradiction' if label == 1 \
        else 'neutral'


print(predict_snli(net, vocab, ['he', 'is', 'good', '.'], ['he', 'is', 'bad', '.']))
