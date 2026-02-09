import math
import torch
import torchvision
from d2l import torch as d2l

d2l.use_svg_display()

data_transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    lambda x: torch.floor(x * 255 / 128).squeeze(dim=0)
])

mnist_train = torchvision.datasets.MNIST(
    root='./temp', train=True, transform=data_transform, download=True)
mnist_test = torchvision.datasets.MNIST(
    root='./temp', train=False, transform=data_transform, download=True)

image, label = mnist_train[2]
print(image.shape, label, image.dtype)

images = torch.stack([mnist_train[i][0] for i in range(10, 38)], dim=0)
labels = torch.tensor([mnist_train[i][1] for i in range(10, 38)])
print(images.shape, labels.shape)

# d2l.show_images(images, 2, 9)
# d2l.plt.show()

X = torch.stack([mnist_train[i][0] for i in range(len(mnist_train))], dim=0)
Y = torch.tensor([mnist_train[i][1] for i in range(len(mnist_train))])
#
n_y = torch.zeros(10)
for y in range(10):
    n_y[y] = (Y == y).sum()
P_y = n_y / n_y.sum()
# 先验Py的概率
print(P_y)
#
n_x = torch.zeros((10, 28, 28))
for y in range(10):
    # Y.numpy() == y 找到 某一个y对应的所有样本的索引，
    # X.numpy()[Y.numpy() == y] 就是这些样本对应的 图像数据
    # sum(axis=0) 就是把这些图像数据在第0维上求和，得到一个28x28的矩阵，表示这个类别的所有图像在每个像素位置上的总和。
    n_x[y] = torch.tensor(X.numpy()[Y.numpy() == y].sum(axis=0))
P_xy = (n_x + 1) / (n_y + 2).reshape(10, 1, 1)

# d2l.show_images(P_xy, 2, 5)
# d2l.plt.show()


def bayes_pred(x):
    x = x.unsqueeze(0)  # (28, 28) -> (1, 28, 28)
    # x为正面的概率为P_xy，x为负面的概率为1-P_xy，全部乘起来就是p(x|y)，
    # 再乘以先验概率P_y就是p(x,y)，最后除以p(x)就得到了后验概率p(y|x)。由于我们只关心哪个类别的后验概率最大，所以我们可以直接比较p(x,y)而不需要计算p(x)。
    p_xy = P_xy * x + (1 - P_xy) * (1 - x)
    # 全部乘起来就是p(x|y)， 连乘
    p_xy = p_xy.reshape(10, -1).prod(dim=1)  # p(x|y)
    return p_xy * P_y


image, label = mnist_test[0]
print(bayes_pred(image))

log_P_xy = torch.log(P_xy)
log_P_xy_neg = torch.log(1 - P_xy)
log_P_y = torch.log(P_y)


def bayes_pred_stable(x):
    x = x.unsqueeze(0)  # (28, 28) -> (1, 28, 28)
    p_xy = log_P_xy * x + log_P_xy_neg * (1 - x)
    p_xy = p_xy.reshape(10, -1).sum(axis=1)  # p(x|y)
    return p_xy + log_P_y


py = bayes_pred_stable(image)
print(py)
print(py.argmax(dim=0) == label)


def predict(X):
    return [bayes_pred_stable(x).argmax(dim=0).type(torch.int32).item()
            for x in X]


X = torch.stack([mnist_test[i][0] for i in range(18)], dim=0)
y = torch.tensor([mnist_test[i][1] for i in range(18)])
preds = predict(X)
d2l.show_images(X, 2, 9, titles=[str(d) for d in preds])

X = torch.stack([mnist_test[i][0] for i in range(len(mnist_test))], dim=0)
y = torch.tensor([mnist_test[i][1] for i in range(len(mnist_test))])
preds = torch.tensor(predict(X), dtype=torch.int32)
print(float((preds == y).sum()) / len(y))  # Validation accuracy
d2l.plt.show()

# TODO debug代码与原理