import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([0.5, 1.5, 2.5], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
print("y:", y)
print("inv:", transform.inv(y))
print("inverse_shape:", transform.inverse_shape(y.shape))
print("input_shape:", x.shape)
