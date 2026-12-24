import torch
from torch.distributions.transforms import ExpTransform

x = torch.tensor([[0.0, 1.0], [-1.0, 2.0]], dtype=torch.float64)
transform = ExpTransform(cache_size=1)
y = transform(x)
output_shape = y.shape
inverse_shape = transform.inv(y).shape
assert output_shape == x.shape
assert inverse_shape == output_shape
assert torch.allclose(transform.inv(y), x)
print(inverse_shape)
