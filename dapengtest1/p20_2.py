import warnings
import torch
import torchvision
from torch import nn
from d2l import torch as d2l

d2l.DATA_HUB['pokemon'] = (d2l.DATA_URL + 'pokemon.zip',
                           'c065c0e2593b8b161a2d7873e42418bf6a21106c')

data_dir = d2l.download_extract('pokemon')
pokemon = torchvision.datasets.ImageFolder(data_dir)

batch_size = 512


# 自定义转换：处理P模式图像，png图像
def convert_palette_to_rgba(img):
    if img.mode == 'P':
        return img.convert('RGBA')
    return img


transformer = torchvision.transforms.Compose([
    torchvision.transforms.Lambda(convert_palette_to_rgba),  # 优先转换模式
    torchvision.transforms.Resize((64, 64)),
    # TOTensor 会将图像的像素值从 [0, 255] 缩放到 [0, 1]
    torchvision.transforms.ToTensor(),
    # 目标就是缩放到 [-1, 1]，因为ttanh激活函数的输出范围是[-1,1]
    # 因为图像的像素值在 [0, 1] 之间，减去 0.5 再除以 0.5 会将其缩放到 [-1, 1] 之间
    torchvision.transforms.Normalize(0.5, 0.5)
])

pokemon.transform = transformer
data_iter = torch.utils.data.DataLoader(
    pokemon, batch_size=batch_size,
    shuffle=True, num_workers=0)

warnings.filterwarnings('ignore')


# d2l.set_figsize((4, 4))
# for X, y in data_iter:
#     # X 的形状是(批量大小, 通道数, 高度, 宽度)(N, C, H, W)
#     # 因为这里面X经过了上面的transformer处理，像素值在[-1,1]，要还原回来到[0,1]，所以要先除以2再加上0.5
#     imgs = X[:20, :, :, :].permute(0, 2, 3, 1) / 2 + 0.5
#     # 显示要求格式为(批量大小, 高度, 宽度, 通道数)(N, H, W, C)
#     d2l.show_images(imgs, num_rows=4, num_cols=5)
#     break


class G_block(nn.Module):
    def __init__(self, out_channels, in_channels=3, kernel_size=4, strides=2,
                 padding=1, **kwargs):
        super(G_block, self).__init__(**kwargs)
        # 转置卷积的输出HW计算公式： (hin-1)*s -2*p + k。 和正常卷积的计算正好相反
        self.conv2d_trans = nn.ConvTranspose2d(in_channels, out_channels,
                                               kernel_size, strides, padding, bias=False)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU()

    def forward(self, X):
        return self.activation(self.batch_norm(self.conv2d_trans(X)))


x = torch.zeros((2, 3, 16, 16))
# x = torch.zeros((2, 3, 1, 1))
g_blk = G_block(20)
print(g_blk(x).shape)

# 生成器模块
n_G = 64
net_G = nn.Sequential(
    G_block(in_channels=100, out_channels=n_G * 8,
            strides=1, padding=0),  # Output: (64 * 8, 4, 4)，输出hw+3
    G_block(in_channels=n_G * 8, out_channels=n_G * 4),  # Output: (64 * 4, 8, 8)，输出2*(hw+3)
    G_block(in_channels=n_G * 4, out_channels=n_G * 2),  # Output: (64 * 2, 16, 16)，输出4*(hw+3)
    G_block(in_channels=n_G * 2, out_channels=n_G),  # Output: (64, 32, 32).输出8*(hw+3)
    nn.ConvTranspose2d(in_channels=n_G, out_channels=3,
                       kernel_size=4, stride=2, padding=1, bias=False),  # Output: (3, 64, 64)，输出16*(hw+3)
    nn.Tanh())  # 将输出缩放到[-1,1]之间

x = torch.zeros((1, 100, 1, 1))
print(net_G(x).shape)
x = torch.zeros((1, 100, 2, 2))
print(net_G(x).shape)


# alphas = [0, .2, .4,  1,.6, .8]
# x = torch.arange(-2, 1, 0.1)
# Y = [nn.LeakyReLU(alpha)(x).detach().numpy() for alpha in alphas]
# d2l.plot(x.detach().numpy(), Y, 'x', 'y', alphas)

# 判别器模块
class D_block(nn.Module):
    def __init__(self, out_channels, in_channels=3, kernel_size=4, strides=2,
                 padding=1, alpha=0.2, **kwargs):
        super(D_block, self).__init__(**kwargs)
        # 输出hw=  （hin+2p - k) / s +1。 和正常卷积的计算公式一样
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size,
                                strides, padding, bias=False)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.LeakyReLU(alpha, inplace=True)

    def forward(self, X):
        return self.activation(self.batch_norm(self.conv2d(X)))


# x = torch.zeros((2, 3, 16, 16))
# d_blk = D_block(20)
# print(d_blk(x).shape)

n_D = 64
net_D = nn.Sequential(
    D_block(n_D),  # Output: (64, 32, 32)
    D_block(in_channels=n_D, out_channels=n_D * 2),  # Output: (64 * 2, 16, 16)
    D_block(in_channels=n_D * 2, out_channels=n_D * 4),  # Output: (64 * 4, 8, 8)
    D_block(in_channels=n_D * 4, out_channels=n_D * 8),  # Output: (64 * 8, 4, 4)
    nn.Conv2d(in_channels=n_D * 8, out_channels=1,
              kernel_size=4, bias=False))  # Output: (1, 1, 1)

x = torch.zeros((1, 3, 64, 64))
print(net_D(x).shape)


def train(net_D, net_G, data_iter, num_epochs, lr, latent_dim,
          device=d2l.try_gpu()):
    loss = nn.BCEWithLogitsLoss(reduction='sum')
    for w in net_D.parameters():
        nn.init.normal_(w, 0, 0.02)
    for w in net_G.parameters():
        nn.init.normal_(w, 0, 0.02)
    net_D, net_G = net_D.to(device), net_G.to(device)
    trainer_hp = {'lr': lr, 'betas': [0.5, 0.999]}
    trainer_D = torch.optim.Adam(net_D.parameters(), **trainer_hp)
    trainer_G = torch.optim.Adam(net_G.parameters(), **trainer_hp)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss',
                            xlim=[1, num_epochs], nrows=2, figsize=(5, 5),
                            legend=['discriminator', 'generator'])
    animator.fig.subplots_adjust(hspace=0.3)
    for epoch in range(1, num_epochs + 1):
        timer = d2l.Timer()
        metric = d2l.Accumulator(3)  # loss_D, loss_G, num_examples
        for X, _ in data_iter:
            batch_size = X.shape[0]
            # 随机噪声
            Z = torch.normal(0, 1, size=(batch_size, latent_dim, 1, 1))
            X, Z = X.to(device), Z.to(device)
            # 先更新判别器参数，再更新生成器参数
            metric.add(d2l.update_D(X, Z, net_D, net_G, loss, trainer_D),
                       d2l.update_G(Z, net_D, net_G, loss, trainer_G),
                       batch_size)
        # 展示训练过程的效果
        Z = torch.normal(0, 1, size=(21, latent_dim, 1, 1), device=device)
        # 还原并且 展示图像
        fake_x = net_G(Z).permute(0, 2, 3, 1) / 2 + 0.5
        # 展示3行7列的图像
        imgs = torch.cat(
            [torch.cat([
                fake_x[i * 7 + j].cpu().detach() for j in range(7)], dim=1)
                for i in range(len(fake_x) // 7)], dim=0)
        animator.axes[1].cla()
        animator.axes[1].imshow(imgs)
        print(f'epoch {epoch}, metrics {metric[0]}, 'f'{metric[1]}', f'{metric[2]}')
        loss_D, loss_G = metric[0] / metric[2], metric[1] / metric[2]
        print(f'epoch {epoch}, loss_D {loss_D:.3f}, loss_G {loss_G:.3f}')
        animator.add(epoch, (loss_D, loss_G))
    print(f'loss_D {loss_D:.3f}, loss_G {loss_G:.3f}, '
          f'{metric[2] / timer.stop():.1f} examples/sec on {str(device)}')


latent_dim, lr, num_epochs = 100, 0.005, 30
train(net_D, net_G, data_iter, num_epochs, lr, latent_dim)

d2l.plt.show()
