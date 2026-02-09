import torch
from torch import nn
from d2l import torch as d2l


def nin_block(in_channels, out_channels, kernel_size, strides, padding):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, strides, padding),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=1), nn.ReLU())


net = nn.Sequential(
    ##参数数量  96*11*11
    # 单层的参数量公式：(kernel x kernel) x（channel_input x channel_output）+channel_output
    # 单层的计算量公式：（channel_input x channel_output) x（kernel x kernel）x（out_map_h x out_map_w）

    #计算模型的参数：11*11*1*96+96+ 1*1*96*96+96 + 1*1*96*96+96=11712+9312+9312=30336
    #需要的内存
    #输入特征图内存：1*1*batch*size*size*in_channels * 4= 128*128*128*4=8M
    #参数内存，精度是fp32 4字节。所以  4*30336=121k
    #输出特征内存：4*128*96*54*54 =143M
    #梯度内存： 4*batch*参数=4*128*(4*30336)=62M
    nin_block(1, 96, kernel_size=11, strides=4, padding=0),
    #54
    ##输出特征内存：4*128*96*26*26=33M
    nn.MaxPool2d(3, stride=2),
    #26
    #输出特征内存：4*128*256*26*26=88M
    #参数  5*5*96*256+256 + 256*256+256+256*256+256=614400+131584=745k
    ##梯度内存： =4*128*745k=382M
    #输出特征内存：4*128*256*26*26 =88M
    nin_block(96, 256, kernel_size=5, strides=1, padding=2),
    #26
    #输出特征内存：4*128*256*12*12=18M

    nn.MaxPool2d(3, stride=2),
    #12
    ##输出特征内存：4*128*512*12*12=37M
    #参数  3*3*256*512+512 + 512*512+512+512*512+512=1180160+525312=1705k
    ##梯度内存： =4*128*1705k=873M
    nin_block(256, 512, kernel_size=3, strides=1, padding=1),
    #12
    #输出特征内存：4*128*512*5*5=6M
    nn.MaxPool2d(3, stride=2),
    #5
    nn.Dropout(0.5),
    # 标签类别数是10
    nin_block(512, 10, kernel_size=3, strides=1, padding=1),
    nn.AdaptiveAvgPool2d((1, 1)),
    # 将四维的输出转成二维的输出，其形状为(批量大小,10)
    nn.Flatten())
#所以整体加起来1G内存左右
# size=224
size = 128
X = torch.rand(size=(1, 1, size, size))
for layer in net:
    X = layer(X)
    print(layer.__class__.__name__, 'output shape:\t', X.shape)

lr, num_epochs, batch_size = 0.1, 30, 128
train_iter, test_iter = d2l.load_data_fashion_mnist(batch_size, resize=size)
d2l.train_ch6(net, train_iter, test_iter, num_epochs, lr, d2l.try_gpu())

#初始参数结果
# loss 0.332, train acc 0.879, test acc 0.883
# 2564.3 examples/sec on cuda:0
# train real cost time=233.983754
# total cost time= 321.367934 s

#输出通道加大，lr改为0.01 后，精度下降
# loss 0.441, train acc 0.838, test acc 0.842
# 2229.6 examples/sec on cuda:0
# train real cost time=269.108533
# total cost time= 350.458529 s


# size改为96
# loss 0.665, train acc 0.749, test acc 0.758
# 11652.9 examples/sec on cuda:0
# train real cost time=51.489396
# total cost time= 105.450469 s


# size=96，epoch 20
# loss 0.225, train acc 0.916, test acc 0.900
# 11633.3 examples/sec on cuda:0
# train real cost time=103.152494
# total cost time= 211.441703 s


# size96 epoch20，去掉一层1x1的卷积
# loss 0.246, train acc 0.909, test acc 0.890
# 12477.2 examples/sec on cuda:0
# train real cost time=96.175382
# total cost time= 216.714385 s

#去掉dropout
# loss 0.323, train acc 0.879, test acc 0.875
# 14019.6 examples/sec on cuda:0
# train real cost time=42.797116
# total cost time= 98.272294 s


# 最佳结果
# epoch=29 test_acc=0.9154
# loss 0.151, train acc 0.944, test acc 0.915
# 7519.8 examples/sec on cuda:0
# train real cost time=239.367409
# total cost time= 415.411549 s
