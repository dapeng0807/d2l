import numpy as np

a = np.array([1, 2, 3, 4])
b = np.array([1, 2, 3, 4])

print(np.power(a, b))
print(np.power(a.reshape(-1,1), b))

