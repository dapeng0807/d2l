import matplotlib.pyplot as plt
import numpy as np


def f(x):
    return x ** 3 - 1 / x


def numerical_lim(f, x, h):
    return (f(x + h) - f(x)) / h


x = np.arange(0, 2, 0.01)

plt.plot(x, f(x))

print(numerical_lim(f, 1, 0.0001))

#x=1的时候，结果是f(1)， 斜率是numerical_lim。 所以是 斜率乘以 x的差值 + y
plt.plot(x, numerical_lim(f, 1, 0.0001) * (x - 1) + f(1))

plt.show()
