import torch
from IPython import display
from mpl_toolkits import mplot3d
from d2l import torch as d2l

#
#
# x = torch.arange(-2, 2, 0.01)
# f = torch.exp(-x**2)
#
#
#
#
# d2l.set_figsize()
# d2l.plt.plot(x, f, color='black')
# d2l.plt.fill_between(x.tolist(), f.tolist())
#
#
#
#
#
# d2l.plt.fill_between(x.tolist()[50:250], f.tolist()[50:250])
#
#

epsilon = 0.05
a = 0
b = 2

x = torch.arange(a, b, epsilon)
f = x / (1 + x ** 2)

approx = torch.sum(epsilon * f)
true = torch.log(torch.tensor([5.])) / 2

# d2l.set_figsize()
# d2l.plt.bar(x, f, width=epsilon, align='edge')
# d2l.plt.plot(x, f, color='black')
# d2l.plt.ylim([0, 1])

print(f'approximation: {approx}, truth: {true}')

# Construct grid and compute function
x, y = torch.meshgrid(torch.linspace(-2, 2, 101), torch.linspace(-2, 2, 101))
z = torch.exp(- x ** 2 - y ** 2)

# Plot function
ax = d2l.plt.figure().add_subplot(111, projection='3d')
ax.plot_wireframe(x, y, z)
d2l.plt.xlabel('x')
d2l.plt.ylabel('y')
d2l.plt.xticks([-2, -1, 0, 1, 2])
d2l.plt.yticks([-2, -1, 0, 1, 2])
d2l.set_figsize()
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_zlim(0, 1.2)
# ax.dist = 12


d2l.plt.show()
