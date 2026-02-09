import os
from datetime import datetime

import matplotlib
import torch
import torchvision
from torch import nn
from d2l import torch as d2l
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dapengtest1.EarlyStopping import EarlyStopping

t1 = datetime.now().timestamp()

#@save
d2l.DATA_HUB['dog_tiny'] = (d2l.DATA_URL + 'kaggle_dog_tiny.zip',
                            '0cb91d09b814ecdc07b50f31f8dcad3e81d6a86d')

# 如果使用Kaggle比赛的完整数据集，请将下面的变量更改为False
demo = False
if demo:
    data_dir = d2l.download_extract('dog_tiny')
else:
    data_dir = os.path.join('..', 'data', 'dog-breed-identification')


def reorg_dog_data(data_dir, valid_ratio):
    labels = d2l.read_csv_labels(os.path.join(data_dir, 'labels.csv'))
    d2l.reorg_train_valid(data_dir, labels, valid_ratio)
    d2l.reorg_test(data_dir)
    print('# 训练样本 :', len(labels))
    print('# 类别 :', len(set(labels.values())))


batch_size = 32 if demo else 128
valid_ratio = 0.1
# 已经完成整理，无需多次整理
# reorg_dog_data(data_dir, valid_ratio)


# print("训练前整理文件:", datetime.now().timestamp() - t1)
# t1 = datetime.now().timestamp()

transform_train = torchvision.transforms.Compose([
    # 随机裁剪图像，所得图像为原始面积的0.08～1之间，高宽比在3/4和4/3之间。
    # 然后，缩放图像以创建224x224的新图像
    torchvision.transforms.RandomResizedCrop(224, scale=(0.08, 1.0),
                                             ratio=(3.0 / 4.0, 4.0 / 3.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    # 随机更改亮度，对比度和饱和度
    torchvision.transforms.ColorJitter(brightness=0.4,
                                       contrast=0.4,
                                       saturation=0.4),
    # 添加随机噪声
    torchvision.transforms.ToTensor(),
    # 标准化图像的每个通道
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])

transform_train = torchvision.transforms.Compose([
    # 随机裁剪图像，所得图像为原始面积的0.08～1之间，高宽比在3/4和4/3之间。
    # 然后，缩放图像以创建224x224的新图像
    torchvision.transforms.RandomResizedCrop(224, scale=(0.25, 1.0),
                                             ratio=(3.0 / 4.0, 4.0 / 3.0)),
    torchvision.transforms.RandomHorizontalFlip(),
    # 随机更改亮度，对比度和饱和度
    torchvision.transforms.ColorJitter(brightness=0.4,
                                       contrast=0.4,
                                       saturation=0.4),
    # 添加随机噪声
    torchvision.transforms.ToTensor(),
    # 标准化图像的每个通道
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])

transform_test = torchvision.transforms.Compose([
    torchvision.transforms.Resize(256),
    # 从图像中心裁切224x224大小的图片
    torchvision.transforms.CenterCrop(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                     [0.229, 0.224, 0.225])])

train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]

train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True, drop_last=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False,
                                         drop_last=True)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False,
                                        drop_last=False)


def get_net2(devices):
    finetune_net = nn.Sequential()
    finetune_net.features = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    # 定义一个新的输出网络，共有120个输出类别
    finetune_net.output_new = nn.Sequential(nn.Linear(1000, 512),
                                            nn.BatchNorm1d(512),
                                            nn.ReLU(),
                                            nn.Dropout(0.3),
                                            nn.Linear(512, 256),
                                            nn.BatchNorm1d(256),
                                            nn.ReLU(),
                                            nn.Dropout(0.3),
                                            nn.Linear(256, 120))
    # 将模型参数分配给用于计算的CPU或GPU
    finetune_net = finetune_net.to(devices[0])
    # 冻结参数
    for param in finetune_net.features.parameters():
        param.requires_grad = False
    return finetune_net


def get_net(devices):
    finetune_net = nn.Sequential()
    resnet34 = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    #最后一层fc不要  (fc): Linear(in_features=512, out_features=1000, bias=True)
    features_list = list(resnet34.children())[:-1]  # 去掉最后一层fc
    finetune_net.features = nn.Sequential(*features_list, nn.Flatten())

    # 定义一个新的输出网络，共有120个输出类别
    finetune_net.output_new = nn.Sequential(
        nn.Linear(512, 4096),
        nn.BatchNorm1d(4096),
        nn.ReLU(),
        nn.Linear(4096, 3072),
        nn.BatchNorm1d(3072),
        nn.ReLU(),
        nn.Linear(3072, 2048),
        nn.BatchNorm1d(2048),
        nn.ReLU(),
        nn.Linear(2048, 1024),
        nn.BatchNorm1d(1024),
        nn.ReLU(),
        nn.Linear(1024, 512),
        nn.BatchNorm1d(512),
        nn.ReLU(),
        nn.Linear(512, 120))
    # 将模型参数分配给用于计算的CPU或GPU
    finetune_net = finetune_net.to(devices[0])
    # 冻结参数
    for param in finetune_net.features.parameters():
        param.requires_grad = False
    return finetune_net


cache_dir = torch.hub.get_dir()
# print(f"模型缓存目录: {cache_dir}")

loss = nn.CrossEntropyLoss(reduction='none')


def evaluate_loss(data_iter, net, devices):
    l_sum, n = 0.0, 0
    for features, labels in data_iter:
        features, labels = features.to(devices[0]), labels.to(devices[0])
        outputs = net(features)
        l = loss(outputs, labels)
        l_sum += l.sum()
        n += labels.numel()
    return (l_sum / n).to('cpu')


def check_and_log_lr(scheduler, optimizer, epoch, val_loss):
    """检查并记录学习率变化"""
    group = optimizer.param_groups[0]
    old_lr = group['lr']
    scheduler.step(val_loss)
    new_lr = group['lr']

    if new_lr < old_lr:
        print(f"Epoch {epoch}: ********学习率开始调整 {old_lr:.7f} to {new_lr:.7f}******")
    return new_lr


def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    matplotlib.use('Agg')
    # 只训练小型自定义输出网络
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    trainer = torch.optim.SGD((param for param in net.parameters()
                               if param.requires_grad), lr=lr,
                              momentum=0.9, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    scheduler = ReduceLROnPlateau(
        trainer,  # 优化器
        mode='min',  # 监控验证集loss，越小越好
        factor=0.5,  # 学习率降低因子：lr = lr * 0.5
        patience=4,  # 5个epoch没有改善则降低学习率
        threshold=0.01,  # 最小改善阈值
        cooldown=2,  # 调整后冷却2个epoch
        min_lr=0.0000001,  # 学习率下限
        threshold_mode='rel'
    )
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss']
    if valid_iter is not None:
        legend.append('valid loss')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    e = EarlyStopping(patience=40)
    break_all = False
    val_loss = 0
    for epoch in range(num_epochs):
        print("当前轮次，epoch=", epoch)
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            features, labels = features.to(devices[0]), labels.to(devices[0])
            trainer.zero_grad()
            output = net(features)
            l = loss(output, labels).sum()
            l.backward()
            trainer.step()
            acc = d2l.accuracy(output, labels)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 3) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], None))
                val_loss = metric[0] / metric[2]
                print("loss=", val_loss, " acc=", metric[1] / metric[2])
                check_and_log_lr(scheduler, trainer, epoch, val_loss)
                if e.step(val_loss, metric[1] / metric[2]):
                    print("连续几次损失无法下降，精度无法提升，停止训练")
                    break_all = True
                    break
        measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                    f'train acc {metric[1] / metric[2]:.3f}')
        if valid_iter is not None:
            valid_loss = evaluate_loss(valid_iter, net, devices)
            animator.add(epoch + 1, (None, valid_loss.detach().cpu()))
        # scheduler.step()

        # check_and_log_lr(scheduler, trainer, epoch, val_loss)
        if break_all:
            break

    if valid_iter is not None:
        measures += f', valid loss {valid_loss:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
                     f' examples/sec on {str(devices)}')


devices, num_epochs, lr, wd = d2l.try_all_gpus(), 40, 1e-6, 1e-8
lr_period, lr_decay, net = 2, 0.9, get_net(devices)
# train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
#       lr_decay)

checkpoint = torch.load('../models/p13_14_20250712_185428.pth', weights_only=True)
net.load_state_dict(checkpoint)

train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

print("训练时间:", int(datetime.now().timestamp() - t1))
t1 = datetime.now().timestamp()


def get_timestamped_filename(base_dir="../models", prefix="p13_14_", extension=".pth"):
    # 获取当前时间（精确到毫秒）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{prefix}{timestamp}{extension}"
    os.makedirs(base_dir, exist_ok=True)  # 创建目录（如果不存在）
    return os.path.join(base_dir, filename)


torch.save(net.state_dict(), get_timestamped_filename())

preds = []
for data, label in test_iter:
    output = torch.nn.functional.softmax(net(data.to(devices[0])), dim=1)
    preds.extend(output.cpu().detach().numpy())
ids = sorted(os.listdir(
    os.path.join(data_dir, 'train_valid_test', 'test', 'unknown')))
with open('submission.csv', 'w') as f:
    f.write('id,' + ','.join(train_valid_ds.classes) + '\n')
    for i, output in zip(ids, preds):
        f.write(i.split('.')[0] + ',' + ','.join(
            [str(num) for num in output]) + '\n')

print("测试数据 推理时间:", int(datetime.now().timestamp() - t1))
