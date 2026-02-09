

import torch
import numpy as np

tensor = torch.Tensor([1, 2, 3])
numpy_array = tensor.numpy()
int_values = numpy_array.astype(int)
print(int_values)