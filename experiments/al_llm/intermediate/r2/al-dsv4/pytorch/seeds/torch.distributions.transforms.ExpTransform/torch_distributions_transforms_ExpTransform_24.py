import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
print(y)
z = transform.inv(y)
print(z)
shape = transform.inverse_shape(y.shape)
print(shape)
