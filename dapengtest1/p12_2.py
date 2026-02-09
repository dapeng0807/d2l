import os
import subprocess
import numpy
import torch
from torch import nn
from d2l import torch as d2l


# GPU计算热身
device = d2l.try_gpu()
device = "cpu"
a = torch.randn(size=(1000, 1000), device=device)
b = torch.mm(a, a)

with d2l.Benchmark('numpy'):
    for _ in range(10):
        a = numpy.random.normal(size=(1000, 1000))
        b = numpy.matmul(a, a)

with d2l.Benchmark('torch'):
    for _ in range(10):
        a = torch.randn(size=(1000, 1000))
        b = torch.mm(a, a)
    # torch.cuda.synchronize(device)