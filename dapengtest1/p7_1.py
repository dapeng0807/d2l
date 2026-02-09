import torch
from torch import nn
from d2l import torch as d2l

net1 = nn.Sequential(
    #公式 (n+2*P-k)/s + 1
    #输入n*3*224*224
    # 这里使用一个11*11的更大窗口来捕捉对象。
    # 同时，步幅为4，以减少输出的高度和宽度。
    # 另外，输出通道的数目远大于LeNet
    nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=1), nn.ReLU(),
    #输出96*54*54
    nn.MaxPool2d(kernel_size=3, stride=2),
    #公式 (n-k)/s+1
    #输出96*26x26
    # 减小卷积窗口，使用填充为2来使得输入与输出的高和宽一致，且增大输出通道数
    nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),
    #输出 256x26x26
    nn.MaxPool2d(kernel_size=3, stride=2),
    #输出 256x12x12
    # 使用三个连续的卷积层和较小的卷积窗口。
    # 除了最后的卷积层，输出通道的数量进一步增加。
    # 在前两个卷积层之后，汇聚层不用于减少输入的高度和宽度
    nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
    #输出 384x12x12
    nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
    #输出384x12x12
    nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
    #输出256x12x12
    nn.MaxPool2d(kernel_size=3, stride=2),
    #输出256x5x5
    nn.Flatten(),
    # 这里，全连接层的输出数量是LeNet中的好几倍。使用dropout层来减轻过拟合
    nn.Linear(6400, 4096), nn.ReLU(),
    nn.Dropout(p=0.5),
    nn.Linear(4096, 4096), nn.ReLU(),
    nn.Dropout(p=0.5),
    # 最后是输出层。由于这里使用Fashion-MNIST，所以用类别数为10，而非论文中的1000
    nn.Linear(4096, 10))


net2 = nn.Sequential(
    #公式 (n+2*P)/s + 1
    #输入n*3*28*28
    # 这里使用一个11*11的更大窗口来捕捉对象。
    # 同时，步幅为4，以减少输出的高度和宽度。
    # 另外，输出通道的数目远大于LeNet
    nn.Conv2d(1, 96, kernel_size=5, stride=1, padding=2), nn.ReLU(),
    #输出96*28x28
    nn.MaxPool2d(kernel_size=3, stride=2),
    #公式 (n-k)/s+1
    #输出96*13x13
    # 减小卷积窗口，使用填充为2来使得输入与输出的高和宽一致，且增大输出通道数
    nn.Conv2d(96, 256, kernel_size=3, padding=1), nn.ReLU(),
    #输出 256x13
    nn.MaxPool2d(kernel_size=3, stride=2),
    #输出 256x6x6
    # 使用三个连续的卷积层和较小的卷积窗口。
    # 除了最后的卷积层，输出通道的数量进一步增加。
    # 在前两个卷积层之后，汇聚层不用于减少输入的高度和宽度
    nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
    #输出 384x6
    nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
    #输出384x6
    nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
    #输出256x6
    nn.MaxPool2d(kernel_size=2, stride=1),
    #输出256x5x5
    nn.Flatten(),
    # 这里，全连接层的输出数量是LeNet中的好几倍。使用dropout层来减轻过拟合
    nn.Linear(6400, 4096), nn.ReLU(),
    nn.Dropout(p=0.7),
    nn.Linear(4096, 4096), nn.ReLU(),
    nn.Dropout(p=0.3),
    # 最后是输出层。由于这里使用Fashion-MNIST，所以用类别数为10，而非论文中的1000
    nn.Linear(4096, 10))

X = torch.randn(1, 1, 224, 224)
X = torch.randn(1, 1, 28, 28)
for layer in net2:
    X = layer(X)
    print(layer.__class__.__name__, 'output shape:\t', X.shape)

batch_size = 64
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size)


lr, num_epochs = 0.05, 10

d2l.train_ch6(net2, train_iter, test_iter, num_epochs, lr, d2l.try_gpu())
d2l.plt.show()


# loss 0.200, train acc 0.926, test acc 0.916
# 10213.1 examples/sec on cuda:0