from math import erf, factorial
import torch
from IPython import display
from d2l import torch as d2l

torch.pi = torch.acos(torch.zeros(1)) * 2  # Define pi in torch

p = 0.3
#
# d2l.set_figsize()
# d2l.plt.stem([0, 1], [1 - p, p], use_line_collection=True)
# d2l.plt.xlabel('x')
# d2l.plt.ylabel('p.m.f.')
# d2l.plt.show()

x = torch.arange(-1, 2, 0.01)


def F(x):
    return 0 if x < 0 else 1 if x > 1 else 1 - p


# d2l.plot(x, torch.tensor([F(y) for y in x]), 'x', 'c.d.f.')
# # d2l.plt.show()
#
# print(1*(torch.rand(10, 10) < p))


n = 5

# d2l.plt.stem([i + 1 for i in range(n)], n * [1 / n], use_line_collection=True)
# d2l.plt.xlabel('x')
# d2l.plt.ylabel('p.m.f.')
# d2l.plt.show()


x = torch.arange(-1, 6, 0.01)


def F(x):
    return 0 if x < 1 else 1 if x > n else torch.floor(x) / n


# d2l.plot(x, torch.tensor([F(y) for y in x]), 'x', 'c.d.f.')
#
# d2l.plt.show()
# print(torch.randint(1, n, size=(10, 10)))

a, b = 1, 3

x = torch.arange(0, 4, 0.01)
p = (x > a).type(torch.float32) * (x < b).type(torch.float32) / (b - a)


# d2l.plot(x, p, 'x', 'p.d.f.')


def F(x):
    return 0 if x < a else 1 if x > b else (x - a) / (b - a)


#
# d2l.plot(x, torch.tensor([F(y) for y in x]), 'x', 'c.d.f.')
#
# d2l.plt.show()

n, p = 10, 0.2


# Compute binomial coefficient
def binom(n, k):
    comb = 1
    for i in range(min(k, n - k)):
        comb = comb * (n - i) // (i + 1)
    return comb


pmf = torch.tensor([p ** i * (1 - p) ** (n - i) * binom(n, i) for i in range(n + 1)])

# d2l.plt.stem([i for i in range(n + 1)], pmf, use_line_collection=True)
# d2l.plt.xlabel('x')
# d2l.plt.ylabel('p.m.f.')


x = torch.arange(-1, 11, 0.01)
cmf = torch.cumsum(pmf, dim=0)


def F(x):
    return 0 if x < 0 else 1 if x > n else cmf[int(x)]


#
# d2l.plot(x, torch.tensor([F(y) for y in x.tolist()]), 'x', 'c.d.f.')
#
# d2l.plt.show()

# m = torch.distributions.binomial.Binomial(n, p)
# print(m.sample(sample_shape=(10, 10)))


lam = 5.0

# xs = [i for i in range(20)]
# pmf = torch.tensor([torch.exp(torch.tensor(-lam)) * lam ** k
#                     / factorial(k) for k in xs])
#
# d2l.plt.stem(xs, pmf, use_line_collection=True)
# d2l.plt.xlabel('x')
# d2l.plt.ylabel('p.m.f.')
# d2l.plt.show()


# p = 0.2
# ns = [1, 10, 100, 1000]
# d2l.plt.figure(figsize=(10, 3))
# for i in range(4):
#     n = ns[i]
#     pmf = torch.tensor([p**i * (1-p)**(n-i) * binom(n, i)
#                         for i in range(n + 1)])
#     d2l.plt.subplot(1, 4, i + 1)
#     d2l.plt.stem([(i - n*p)/torch.sqrt(torch.tensor(n*p*(1 - p)))
#                   for i in range(n + 1)], pmf,
#                  use_line_collection=True)
#     d2l.plt.xlim([-4, 4])
#     d2l.plt.xlabel('x')
#     d2l.plt.ylabel('p.m.f.')
#     d2l.plt.title("n = {}".format(n))


mu, sigma = 0, 1


x = torch.arange(-3, 3, 0.01)
# p = 1 / torch.sqrt(2 * torch.pi * sigma ** 2) * torch.exp(
#     -(x - mu) ** 2 / (2 * sigma ** 2))
#
# d2l.plot(x, p, 'x', 'p.d.f.')


def phi(x):
    return (1.0 + erf((x - mu) / (sigma * torch.sqrt(torch.tensor(2.))))) / 2.0


d2l.plot(x, torch.tensor([phi(y) for y in x.tolist()]), 'x', 'c.d.f.')
d2l.plt.show()
