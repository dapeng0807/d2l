import collections
import math
import os
import shutil
from datetime import datetime

import matplotlib
import pandas as pd
import torch
import torchvision
from torch import nn
from d2l import torch as d2l
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dapengtest1.EarlyStopping import EarlyStopping

t1 = datetime.now().timestamp()
#@save
d2l.DATA_HUB['cifar10_tiny'] = (d2l.DATA_URL + 'kaggle_cifar10_tiny.zip',
                                '2068874e4b9a9f0fb07ebe0ad2b29754449ccacd')

# 如果使用完整的Kaggle竞赛的数据集，设置demo为False
demo = True
demo = False

if demo:
    data_dir = d2l.download_extract('cifar10_tiny')
else:
    data_dir = '../data/cifar-10/'


#@save
def read_csv_labels(fname):
    """读取fname来给标签字典返回一个文件名"""
    with open(fname, 'r') as f:
        # 跳过文件头行(列名)
        lines = f.readlines()[1:]
    #     rstrip() 属于 Python 字符串对象的内置方法，其作用是把字符串末尾的特定字符删除
    tokens = [l.rstrip().split(',') for l in lines]
    return dict((name, label) for name, label in tokens)


labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
print('# 训练样本 :', len(labels))
print('# 类别 :', len(set(labels.values())))


#@save
def copyfile(filename, target_dir):
    """将文件复制到目标目录"""
    os.makedirs(target_dir, exist_ok=True)
    shutil.copy(filename, target_dir)


#@save
def reorg_train_valid(data_dir, labels, valid_ratio):
    """将验证集从原始的训练集中拆分出来"""
    # 训练数据集中样本最少的类别中的样本数
    # most_common 是按照类别大小排序，有高到底 。 [-1]是返回数量最小的类别(类别，数量）结构。 [1]是返回那个类别对应的数量
    n = collections.Counter(labels.values()).most_common()[-1][1]
    # 验证集中每个类别的样本数
    n_valid_per_label = max(1, math.floor(n * valid_ratio))
    label_count = {}
    for train_file in os.listdir(os.path.join(data_dir, 'train')):
        label = labels[train_file.split('.')[0]]
        fname = os.path.join(data_dir, 'train', train_file)
        # 训练集和验证集总和放在一起。  目录结构是 \\train_valid_test\\train\{label}\\xx.png.
        # label是具体的类别，同一个类别的图像都放在一个目录下
        copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                     'train_valid', label))
        if label not in label_count or label_count[label] < n_valid_per_label:
            # n_valid_per_label 数量内的文件 当做验证集
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'valid', label))
            label_count[label] = label_count.get(label, 0) + 1
        else:
            # 剩余的文件是训练集，目录结构都一样
            copyfile(fname, os.path.join(data_dir, 'train_valid_test',
                                         'train', label))
    return n_valid_per_label


#@save
def reorg_test(data_dir):
    """在预测期间整理测试集，以方便读取"""
    for test_file in os.listdir(os.path.join(data_dir, 'test')):
        # 把要推理的文件 故意放在\\train_valid_test\\train\unknown\\xx.png. 下面
        copyfile(os.path.join(data_dir, 'test', test_file),
                 os.path.join(data_dir, 'train_valid_test', 'test',
                              'unknown'))


def reorg_cifar10_data(data_dir, valid_ratio):
    labels = read_csv_labels(os.path.join(data_dir, 'trainLabels.csv'))
    # 按照需要重新规整了文件夹。按照ImageFolder 标准结构
    # 训练集  \\train_valid_test\\train\{label}\\xx.png
    # 验证集 \\train_valid_test\\valid\{label}\\xx.png
    # 要推理的 \\train_valid_test\\train\unknown\\xx.png
    reorg_train_valid(data_dir, labels, valid_ratio)
    reorg_test(data_dir)


print("训练前:", datetime.now().timestamp() - t1)
t1 = datetime.now().timestamp()

batch_size = 32 if demo else 128
valid_ratio = 0.1
# 文件已经整理好了，无需再次整理
# reorg_cifar10_data(data_dir, valid_ratio)

transform_train = torchvision.transforms.Compose([
    # 在高度和宽度上将图像放大到40像素的正方形
    torchvision.transforms.Resize(40),

    # 生成一个面积为原始图像面积0.64～1倍的，ratio为1:1的小正方行
    # 然后将其缩放为高度和宽度均为32像素的正方形
    torchvision.transforms.RandomResizedCrop(32, scale=(0.64, 1.0),
                                             ratio=(1.0, 1.0)),
    # 随机水平翻转，50%的概率
    torchvision.transforms.RandomHorizontalFlip(),
    torchvision.transforms.ToTensor(),
    # 标准化图像的每个通道
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])

transform_train2 = torchvision.transforms.Compose([
    # 在高度和宽度上将图像放大到40像素的正方形
    torchvision.transforms.Resize(40),

    # 生成一个面积为原始图像面积0.64～1倍的，ratio为1:1的小正方行
    # 然后将其缩放为高度和宽度均为32像素的正方形
    torchvision.transforms.RandomResizedCrop(32, scale=(0.4, 1.0),
                                             ratio=(1.0, 1.0)),

    torchvision.transforms.RandomAffine(
        degrees=30,  # 随机旋转±15度
        translate=(0.1, 0.1),  # 随机平移±10%
        shear=10  # 随机剪切±10度
    ),

    # 随机调整图像的亮度、对比度、饱和度和色调
    torchvision.transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    torchvision.transforms.RandomGrayscale(p=0.1),

    torchvision.transforms.ToTensor(),
    # 标准化图像的每个通道
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])

transform_test = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize([0.4914, 0.4822, 0.4465],
                                     [0.2023, 0.1994, 0.2010])])

print("图像增广:", datetime.now().timestamp() - t1)
t1 = datetime.now().timestamp()

# 这个for循环写法 标准的python范式，要好好学习
train_ds, train_valid_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_train) for folder in ['train', 'train_valid']]

valid_ds, test_ds = [torchvision.datasets.ImageFolder(
    os.path.join(data_dir, 'train_valid_test', folder),
    transform=transform_test) for folder in ['valid', 'test']]

# drop_last=true 训练时丢弃最后一个 不满足batch_size的数据
train_iter, train_valid_iter = [torch.utils.data.DataLoader(
    dataset, batch_size, shuffle=True, drop_last=True)
    for dataset in (train_ds, train_valid_ds)]

valid_iter = torch.utils.data.DataLoader(valid_ds, batch_size, shuffle=False,
                                         drop_last=True)

test_iter = torch.utils.data.DataLoader(test_ds, batch_size, shuffle=False,
                                        drop_last=False)

print("转换成迭代器:", datetime.now().timestamp() - t1)
t1 = datetime.now().timestamp()


def get_net():
    num_classes = 10
    net = d2l.resnet18(num_classes, 3)
    return net


loss = nn.CrossEntropyLoss(reduction="none")


def check_and_log_lr(scheduler, optimizer, epoch, val_loss):
    """检查并记录学习率变化"""
    group = optimizer.param_groups[0]
    old_lr = group['lr']
    scheduler.step(val_loss)
    new_lr = group['lr']

    if new_lr < old_lr:
        print(f"Epoch {epoch}: 学习率开始调整 {old_lr:.6f} to {new_lr:.6f}")
    return new_lr


def train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
          lr_decay):
    matplotlib.use('Agg')

    trainer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9,
                              weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.StepLR(trainer, lr_period, lr_decay)
    # 初始化学习率调度器
    scheduler = ReduceLROnPlateau(
        trainer,  # 优化器
        mode='min',  # 监控验证集loss，越小越好
        factor=0.4,  # 学习率降低因子：lr = lr * 0.5
        patience=2,  # 5个epoch没有改善则降低学习率
        threshold=0.01,  # 最小改善阈值
        cooldown=4,  # 调整后冷却2个epoch
        min_lr=0.000001,  # 学习率下限
        threshold_mode='rel'
    )
    num_batches, timer = len(train_iter), d2l.Timer()
    legend = ['train loss', 'train acc']
    if valid_iter is not None:
        legend.append('valid acc')
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=legend)
    # nn.DataParallel 是 PyTorch 中用于在多 GPU 上并行训练模型的工具，
    # 通过数据并行（Data Parallelism）的方式加速训练过程。这段代码将模型部署到多个 GPU 上，并解释如
    net = nn.DataParallel(net, device_ids=devices).to(devices[0])
    e = EarlyStopping()
    break_all = False
    val_loss = 0

    for epoch in range(num_epochs):
        print("当前轮次，epoch=", epoch)
        net.train()
        metric = d2l.Accumulator(3)
        for i, (features, labels) in enumerate(train_iter):
            timer.start()
            l, acc = d2l.train_batch_ch13(net, features, labels,
                                          loss, trainer, devices)
            metric.add(l, acc, labels.shape[0])
            timer.stop()
            if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
                animator.add(epoch + (i + 1) / num_batches,
                             (metric[0] / metric[2], metric[1] / metric[2],
                              None))
            if i == num_batches - 1:
                val_loss = metric[0] / metric[2]
                print("loss=", val_loss, " acc=", metric[1] / metric[2])
                if e.step(val_loss, metric[1] / metric[2]):
                    print("连续几次损失无法下降，精度无法提升，停止训练")
                    break_all = True
                    break

        if valid_iter is not None:
            valid_acc = d2l.evaluate_accuracy_gpu(net, valid_iter)
            animator.add(epoch + 1, (None, None, valid_acc))

        # scheduler.step()

        check_and_log_lr(scheduler, trainer, epoch, val_loss)
        if break_all:
            break

    measures = (f'train loss {metric[0] / metric[2]:.3f}, '
                f'train acc {metric[1] / metric[2]:.3f}')
    if valid_iter is not None:
        measures += f', valid acc {valid_acc:.3f}'
    print(measures + f'\n{metric[2] * num_epochs / timer.sum():.1f}'
                     f' examples/sec on {str(devices)}')


# devices, num_epochs, lr, wd = d2l.try_all_gpus(), 50, 2e-4, 5e-4
devices, num_epochs, lr, wd = d2l.try_all_gpus(), 50, 1e-3, 1e-5
# 没循环4次， 学习率乘以0.9
lr_period, lr_decay, net = 4, 0.9, get_net()
# train(net, train_iter, valid_iter, num_epochs, lr, wd, devices, lr_period,
#       lr_decay)

# d2l.plt.show()


net, preds = get_net(), []

checkpoint = torch.load('../models/p13_13_20250706_215225_251.pth', weights_only=True)
net.load_state_dict(checkpoint)

train(net, train_valid_iter, None, num_epochs, lr, wd, devices, lr_period,
      lr_decay)

print("训练时间:", int(datetime.now().timestamp() - t1))
t1 = datetime.now().timestamp()


def get_timestamped_filename(base_dir="../models", prefix="p13_13_", extension=".pth"):
    # 获取当前时间（精确到毫秒）
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # 去掉最后3位（微秒→毫秒）
    filename = f"{prefix}{timestamp}{extension}"
    os.makedirs(base_dir, exist_ok=True)  # 创建目录（如果不存在）
    return os.path.join(base_dir, filename)


torch.save(net.state_dict(), get_timestamped_filename())

# print("保存模型时间:", datetime.now().timestamp() - t1)
# t1 = datetime.now().timestamp()


# loaded_model.load_state_dict(torch.load('model_params.pth'))

for X, _ in test_iter:
    y_hat = net(X.to(devices[0]))
    preds.extend(y_hat.argmax(dim=1).type(torch.int32).cpu().numpy())
sorted_ids = list(range(1, len(test_ds) + 1))
sorted_ids.sort(key=lambda x: str(x))
df = pd.DataFrame({'id': sorted_ids, 'label': preds})
df['label'] = df['label'].apply(lambda x: train_valid_ds.classes[x])
df.to_csv('submission.csv', index=False)

print("测试数据 推理时间:", int(datetime.now().timestamp() - t1))

matplotlib.use('TkAgg')
d2l.plt.show()

# 训练结果看印象笔记
#
