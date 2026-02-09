import torch
from torch.nn import NLLLoss


def nansum(x):
    # Define nansum, as pytorch does not offer it inbuilt.
    return x[~torch.isnan(x)].sum()


def self_information(p):
    return -torch.log2(torch.tensor(p)).item()


print(self_information(1 / 64))


def entropy(p):
    entropy = - p * torch.log2(p)
    # Operator `nansum` will sum up the non-nan number
    out = nansum(entropy)
    return out


print(entropy(torch.tensor([0.1, 0.5, 0.1, 0.3])))


def joint_entropy(p_xy):
    joint_ent = -p_xy * torch.log2(p_xy)
    # Operator `nansum` will sum up the non-nan number
    out = nansum(joint_ent)
    return out


print(joint_entropy(torch.tensor([[0.1, 0.5], [0.1, 0.3]])))


def conditional_entropy(p_xy, p_x):
    # 根据贝叶斯推断，p(y|x) = p(x,y) / p(x)，
    # 所以条件熵的计算公式为H(Y|X) = -∑ p(x,y) log2(p(y|x))，其中p(y|x) = p(x,y) / p(x)。因此，我们首先需要计算p(y|x)，然后再计算条件熵。
    p_y_given_x = p_xy / p_x
    cond_ent = -p_xy * torch.log2(p_y_given_x)
    # Operator `nansum` will sum up the non-nan number
    out = nansum(cond_ent)
    return out


print(conditional_entropy(torch.tensor([[0.1, 0.5], [0.2, 0.3]]),
                          torch.tensor([0.2, 0.8])))


def mutual_information(p_xy, p_x, p_y):
    p = p_xy / (p_x * p_y)
    mutual = p_xy * torch.log2(p)
    # Operator `nansum` will sum up the non-nan number
    out = nansum(mutual)
    return out


print(mutual_information(torch.tensor([[0.1, 0.5], [0.1, 0.3]]),
                         torch.tensor([0.2, 0.8]), torch.tensor([[0.75, 0.25]])))


def kl_divergence(p, q):
    kl = p * torch.log2(p / q)
    out = nansum(kl)
    return out.abs().item()


torch.manual_seed(1)

tensor_len = 10000
p = torch.normal(0, 1, (tensor_len,))
q1 = torch.normal(-1, 1, (tensor_len,))
q2 = torch.normal(1, 1, (tensor_len,))

p = torch.sort(p)[0]
q1 = torch.sort(q1)[0]
q2 = torch.sort(q2)[0]

kl_pq1 = kl_divergence(p, q1)
kl_pq2 = kl_divergence(p, q2)
similar_percentage = abs(kl_pq1 - kl_pq2) / ((kl_pq1 + kl_pq2) / 2) * 100
print(kl_pq1, kl_pq2, similar_percentage)

kl_q2p = kl_divergence(q2, p)
differ_percentage = abs(kl_q2p - kl_pq2) / ((kl_q2p + kl_pq2) / 2) * 100
print(kl_q2p, differ_percentage)


# p=y是真实标签， q=y_hat是预测标签，
# 交叉熵的计算公式为H(p, q) = -∑ p(x) log2(q(x))，
# 其中p(x)是真实标签的概率分布，q(x)是预测标签的概率分布。
# 由于p是一个one-hot编码的向量，所以只有一个元素为1，其余元素为0，因此交叉熵的计算可以简化为H(p, q) = -log2(q(y))，
# 其中y是真实标签对应的索引。因此，我们可以直接使用torch.log来计算交叉熵，而不需要使用torch.log2。
def cross_entropy(y_hat, y):
    ce = -torch.log(y_hat[range(len(y_hat)), y])
    return ce.mean()


labels = torch.tensor([0, 2])
preds = torch.tensor([[0.3, 0.6, 0.1], [0.2, 0.3, 0.5]])

print(cross_entropy(preds, labels))
