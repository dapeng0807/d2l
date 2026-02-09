import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
from torchvision.utils import save_image

pretrained_net = torchvision.models.resnet18(pretrained=True)
# print(list(pretrained_net.children())[-3:])


net = nn.Sequential(*list(pretrained_net.children())[:-2])
# print(net)

# X = torch.rand(size=(1, 3, 320, 480))
# print(net(X).shape)
#
# X = torch.rand(size=(1, 3, 3200, 4800))
# print(net(X).shape)

num_classes = 21
# 输出通道数 = 类别数：每个通道对应一个类别，通道上的每个像素值表示该像素属于该类别的概率
net.add_module('final_conv', nn.Conv2d(512, num_classes, kernel_size=1))

#公式为 (h-1)*stride -2p + kernerl
#若stride=s, kernel=2s,padding=s/2 ，正好啊可以放大s倍
net.add_module('transpose_conv', nn.ConvTranspose2d(num_classes, num_classes,
                                                    kernel_size=64, padding=16, stride=32))




def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1),
          torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * \
           (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight


# conv_trans = nn.ConvTranspose2d(3, 3, kernel_size=4, padding=1, stride=2,
#                                 bias=False)
# conv_trans.weight.data.copy_(bilinear_kernel(3, 3, 4));
# img = torchvision.transforms.ToTensor()(d2l.Image.open('../img/catdog.jpg'))
# X = img.unsqueeze(0)
# Y = conv_trans(X)
# out_img = Y[0].permute(1, 2, 0).detach()

# save_image(out_img.permute(2,0,1), 'output-new.jpg')
#
# d2l.set_figsize()
# d2l.plt.figure(1)  # 指定图形编号为1
# print('input image shape:', img.permute(1, 2, 0).shape)
# d2l.plt.imshow(img.permute(1, 2, 0))
#
# d2l.plt.figure(2)  # 指定图形编号为2
# print('output image shape:', out_img.shape)
# d2l.plt.imshow(out_img)
# d2l.plt.show()


W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.data.copy_(W)

batch_size, crop_size = 32, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)


#inputs：形状为[B, C, H, W]的预测张量（B = 批次大小，C = 类别数，H/W = 高度 / 宽度）
# targets：形状为[B, H, W]的真实标签（每个像素对应一个类别）
def loss(inputs, targets):
    # mean(1)在第 1 维（即 H 维度，高度方向）上求平均。
    # 再次mean(1)在第 1 维（即 W 维度，宽度方向）上求平均。
    return F.cross_entropy(inputs, targets, reduction='none').mean(1).mean(1)


num_epochs, lr, wd, devices = 15, 0.001, 1e-3, d2l.try_all_gpus()
trainer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=wd)
net2 = None
# net2 =  torch.load('p13_11.py.net')
if net2 is None:
    d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
    torch.save(net, 'p13_11.py.net')
else:
    net = net2


def predict(img):
    # img是(3,320,480)即（channel，h，w）
    # 归一化，再添加batch=1 ， x=（batchsize，channel，h，w）（1,3，320,480）
    X = test_iter.dataset.normalize_image(img).unsqueeze(0)
    # net(X.to(devices[0])) 返回 （batchsize，c，h，w）， 是每个像素再 channel上的概率，显然像素再哪个channel概率高，就属于哪个channel。所以argmax
    pred = net(X.to(devices[0])).argmax(dim=1)
    # 重新去掉batchsize，返回（h,w)
    return pred.reshape(pred.shape[1], pred.shape[2])


def label2image(pred):
    colormap = torch.tensor(d2l.VOC_COLORMAP, device=devices[0])
    X = pred.long()
    return colormap[X, :]


voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 320, 480)
    X = torchvision.transforms.functional.crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X.permute(1,2,0), pred.cpu(),
             torchvision.transforms.functional.crop(
                 test_labels[i], *crop_rect).permute(1,2,0)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2)

d2l.plt.show()