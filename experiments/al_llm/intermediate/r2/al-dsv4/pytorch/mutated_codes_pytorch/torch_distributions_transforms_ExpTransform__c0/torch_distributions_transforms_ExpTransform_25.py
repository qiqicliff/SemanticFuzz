import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float32)
transform = ExpTransform(cache_size=2)
y = transform(x)
print(y)
print(transform.inv(y))
s = transform.inverse_shape(torch.empty(2, 2).shape)
print(s)
