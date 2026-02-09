import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l


#改为 batchnorm，relu，卷积

class Residual(nn.Module):  #@save
    def __init__(self, input_channels, num_channels,
                 use_1x1conv=False, strides=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, num_channels,
                               kernel_size=3, padding=1, stride=strides)
        self.conv2 = nn.Conv2d(num_channels, num_channels,
                               kernel_size=3, padding=1)
        if use_1x1conv:
            #1x1的作用，当输入channel与输出channel 不同时，需要1x1来调整，所以必须要存在
            self.conv3 = nn.Conv2d(input_channels, num_channels,
                                   kernel_size=1, stride=strides)
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm2d(input_channels)
        self.bn2 = nn.BatchNorm2d(num_channels)
        self.bn3 = nn.BatchNorm2d(num_channels)

    def forward1(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.conv3(X)
        Y += X
        return F.relu(Y)

    # 改为 batch norm，relu，卷积
    def forward(self, X):
        Y = self.conv1(F.relu(self.bn1(X)))
        Y = self.conv2(F.relu(self.bn2(Y)))

        if self.conv3:
            X = self.conv3(X)
        Y = self.bn3(Y + X)
        return F.relu(Y)


blk = Residual(3, 3)
X1 = torch.rand(4, 3, 6, 6)
Y1 = blk(X1)
print(Y1.shape)
blk = Residual(3, 6, use_1x1conv=True, strides=2)
print(blk(X1).shape)


def resnet_block(input_channels, num_channels, num_residuals,
                 first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(input_channels, num_channels,
                                use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels, num_channels))
    return blk


#224 --> 112-->56
b1 = nn.Sequential(nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3),
                   nn.BatchNorm2d(64), nn.ReLU(),
                   nn.MaxPool2d(kernel_size=3, stride=2, padding=1))
#56 --> 56
b2 = nn.Sequential(*resnet_block(64, 64, 2, first_block=True))
#56 --> 28
b3 = nn.Sequential(*resnet_block(64, 128, 2))
#28 -->14
b4 = nn.Sequential(*resnet_block(128, 256, 2))
#14 --> 7
b5 = nn.Sequential(*resnet_block(256, 512, 2))

net = nn.Sequential(b1, b2, b3, b4, b5,
                    nn.AdaptiveAvgPool2d((1, 1)),  #(n 512 1 1)
                    nn.Flatten(), nn.Linear(512, 10))

X1 = torch.rand(size=(1, 1, 224, 224))
for layer in net:
    X1 = layer(X1)
    print(layer.__class__.__name__, 'output shape:\t', X1.shape)

lr, num_epochs, batch_size = 0.01, 20, 128
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size, resize=96)
d2l.train_ch6(net, train_iter, test_iter, num_epochs, lr, d2l.try_gpu())

# lr, num_epochs, batch_size = 0.05, 10, 256
# loss 0.019, train acc 0.995, test acc 0.906
# 5273.1 examples/sec on cuda:0
# train cost time=113.784459
# total cost time= 170.232289 s


# lr, num_epochs, batch_size = 0.01, 20, 128
# loss 0.002, train acc 1.000, test acc 0.916
# 5471.5 examples/sec on cuda:0
# train cost time=219.316535
# total cost time= 333.104216 s