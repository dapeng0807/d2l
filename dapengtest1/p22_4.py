import numpy as np
import torch
from IPython import display
from mpl_toolkits import mplot3d
from d2l import torch as d2l


def f(x, y):
    return torch.log(torch.exp(x) + torch.exp(y))


def grad_f(x, y):
    return torch.tensor([torch.exp(x) / (torch.exp(x) + torch.exp(y)),
                         torch.exp(y) / (torch.exp(x) + torch.exp(y))])


epsilon = torch.tensor([0.01, -0.03])
grad_approx = (f(torch.tensor([0.]), torch.log(torch.tensor([2.])))
               + epsilon.dot(grad_f(torch.tensor([0.]), torch.log(torch.tensor(2.)))))
true_value = f(torch.tensor([0.]) + epsilon[0], torch.log(torch.tensor([2.])) + epsilon[1])

print(f'approximation: {grad_approx}, true Value: {true_value}')

x = torch.arange(-2, 3, 0.01)
f = (3 * x ** 4) - (4 * x ** 3) - (12 * x ** 2)

# d2l.plot(x, f, 'x', 'f(x)')

w, x, y, z = -1, 0, -2, 1
a, b = (w + x + y + z) ** 2, (w + x - y - z) ** 2
u, v = (a + b) ** 2, (a - b) ** 2
f = (u + v) ** 2
print(f'    f at {w}, {x}, {y}, {z} is {f}')

# Compute the single step partials
df_du, df_dv = 2 * (u + v), 2 * (u + v)
du_da, du_db, dv_da, dv_db = 2 * (a + b), 2 * (a + b), 2 * (a - b), -2 * (a - b)
da_dw, db_dw = 2 * (w + x + y + z), 2 * (w + x - y - z)

# Compute the final result from inputs to outputs
du_dw, dv_dw = du_da * da_dw + du_db * db_dw, dv_da * da_dw + dv_db * db_dw
df_dw = df_du * du_dw + df_dv * dv_dw
print(f'df/dw at {w}, {x}, {y}, {z} is {df_dw}')

# Compute the value of the function from inputs to outputs
w, x, y, z = -1, 0, -2, 1
a, b = (w + x + y + z) ** 2, (w + x - y - z) ** 2
u, v = (a + b) ** 2, (a - b) ** 2
f = (u + v) ** 2
print(f'f at {w}, {x}, {y}, {z} is {f}')

# Compute the derivative using the decomposition above
# First compute the single step partials
df_du, df_dv = 2 * (u + v), 2 * (u + v)
du_da, du_db, dv_da, dv_db = 2 * (a + b), 2 * (a + b), 2 * (a - b), -2 * (a - b)
da_dw, db_dw = 2 * (w + x + y + z), 2 * (w + x - y - z)
da_dx, db_dx = 2 * (w + x + y + z), 2 * (w + x - y - z)
da_dy, db_dy = 2 * (w + x + y + z), -2 * (w + x - y - z)
da_dz, db_dz = 2 * (w + x + y + z), -2 * (w + x - y - z)

# Now compute how f changes when we change any value from output to input
df_da, df_db = df_du * du_da + df_dv * dv_da, df_du * du_db + df_dv * dv_db
df_dw, df_dx = df_da * da_dw + df_db * db_dw, df_da * da_dx + df_db * db_dx
df_dy, df_dz = df_da * da_dy + df_db * db_dy, df_da * da_dz + df_db * db_dz

print(f'df/dw at {w}, {x}, {y}, {z} is {df_dw}')
print(f'df/dx at {w}, {x}, {y}, {z} is {df_dx}')
print(f'df/dy at {w}, {x}, {y}, {z} is {df_dy}')
print(f'df/dz at {w}, {x}, {y}, {z} is {df_dz}')

# Initialize as ndarrays, then attach gradients
w = torch.tensor([-1.], requires_grad=True)
x = torch.tensor([0.], requires_grad=True)
y = torch.tensor([-2.], requires_grad=True)
z = torch.tensor([1.], requires_grad=True)
# Do the computation like usual, tracking gradients
a, b = (w + x + y + z) ** 2, (w + x - y - z) ** 2
u, v = (a + b) ** 2, (a - b) ** 2
f = (u + v) ** 2

# Execute backward pass
f.backward()

print(f'df/dw at {w.data.item()}, {x.data.item()}, {y.data.item()}, '
      f'{z.data.item()} is {w.grad.data.item()}')
print(f'df/dx at {w.data.item()}, {x.data.item()}, {y.data.item()}, '
      f'{z.data.item()} is {x.grad.data.item()}')
print(f'df/dy at {w.data.item()}, {x.data.item()}, {y.data.item()}, '
      f'{z.data.item()} is {y.grad.data.item()}')
print(f'df/dz at {w.data.item()}, {x.data.item()}, {y.data.item()}, '
      f'{z.data.item()} is {z.grad.data.item()}')


# Construct grid and compute function
x, y = torch.meshgrid(torch.linspace(-2, 2, 101),
                      torch.linspace(-2, 2, 101))

z = x * torch.exp(- x ** 2 - y ** 2)

# Compute approximating quadratic with gradient and Hessian at (1, 0)
w = torch.exp(torch.tensor([-1.])) * (-1 - (x + 1) + 2 * (x + 1) ** 2 + 2 * y ** 2)

# Plot function
ax = d2l.plt.figure().add_subplot(111, projection='3d')
ax.plot_wireframe(x.numpy(), y.numpy(), z.numpy(),
                  **{'rstride': 10, 'cstride': 10})
ax.plot_wireframe(x.numpy(), y.numpy(), w.numpy(),
                  **{'rstride': 10, 'cstride': 10}, color='purple')
d2l.plt.xlabel('x')
d2l.plt.ylabel('y')
d2l.set_figsize()
ax.set_xlim(-2, 2)
ax.set_ylim(-2, 2)
ax.set_zlim(-1, 1)
# ax.dist = 12

d2l.plt.show()
