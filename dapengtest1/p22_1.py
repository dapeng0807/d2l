import torch
import torchvision
from IPython import display
from torchvision import transforms
from d2l import torch as d2l


def angle(v, w):
    return torch.acos(v.dot(w) / (torch.norm(v) * torch.norm(w)))


print(angle(torch.tensor([0, 1, 2], dtype=torch.float32), torch.tensor([2.0, 3, 4])))

# Load in the dataset
trans = [transforms.ToTensor()]
trans = transforms.Compose(trans)
train = torchvision.datasets.FashionMNIST(root="../data", transform=trans,
                                          train=True, download=True)
test = torchvision.datasets.FashionMNIST(root="../data", transform=trans,
                                         train=False, download=True)

X_train_0 = torch.stack(
    [x[0] * 256 for x in train if x[1] == 0]).type(torch.float32)
X_train_1 = torch.stack(
    [x[0] * 256 for x in train if x[1] == 1]).type(torch.float32)
X_test = torch.stack(
    [x[0] * 256 for x in test if x[1] == 0 or x[1] == 1]).type(torch.float32)
y_test = torch.stack([torch.tensor(x[1]) for x in test
                      if x[1] == 0 or x[1] == 1]).type(torch.float32)

# Compute averages
ave_0 = torch.mean(X_train_0, axis=0)
ave_1 = torch.mean(X_train_1, axis=0)
# Plot average t-shirt
d2l.set_figsize()
d2l.plt.imshow(ave_0.reshape(28, 28).tolist(), cmap='Greys')
# d2l.plt.show()

# Print test set accuracy with eyeballed threshold
w = (ave_1 - ave_0).T
#求内积，有2000个样本，每个样本有784个特征，w也是784个特征，内积会比较大。 -160万是经验值
predictions = X_test.reshape(2000, -1) @ (w.flatten()) > -1600000

# Accuracy
print(torch.mean((predictions.type(y_test.dtype) == y_test).float(), dtype=torch.float64))

M = torch.tensor([[1, 2], [1, 4]], dtype=torch.float32)
M_inv = torch.tensor([[2, -1], [-0.5, 0.5]])
print(M_inv @ M)

print(torch.det(torch.tensor([[1, -1], [2, 3]], dtype=torch.float32)))

# Define tensors
B = torch.tensor([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])
A = torch.tensor([[1, 2], [3, 4]])
v = torch.tensor([1, 2])

# Print out the shapes
print(A.shape)
print(B.shape)
print(v.shape)
# Reimplement matrix multiplication
print(torch.einsum("ij, j -> i", A, v), A@v)
print(torch.einsum("ijk, il, j -> kl", B, A, v))