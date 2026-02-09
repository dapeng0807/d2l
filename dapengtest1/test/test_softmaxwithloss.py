import torch
import torch.nn as nn

# 创建损失函数实例
loss_fn = nn.CrossEntropyLoss(reduction='none')

# 模拟模型输出（batch_size=2，类别数=3）
logits = torch.tensor([
    [0, 2],
    [0, 2]
], dtype=torch.float32)

# 模拟真实标签
targets = torch.tensor([0, 1], dtype=torch.long)  # 样本1属于类别0，样本2属于类别1

# 计算损失
loss = loss_fn(logits, targets)
print(f"损失值: {loss}")


# 先softmax， 然后计算  -y真实log（yi）
# e^2 +e^0 = 8.389
# e^2/8.389 = 0.8808
# -y *logy = -1* ln0.8808  = 0.1269


#或者是简化版本 指数幂求和在ln  减去自身  log(ex1+e^x2.。）-xn
# ln(e^2+e^0)-2 = 0.1269
#ln(e^2+e^0)-0 = 2.1269