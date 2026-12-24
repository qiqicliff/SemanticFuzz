import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.0, 1.0], [-1.0, 2.0]], dtype=torch.float32)
transform = ExpTransform(cache_size=0)
y = transform(x)
assert y.shape == x.shape
assert torch.allclose(y, torch.exp(x))
input_shape = torch.Size([2, 2])
output_shape = transform.forward_shape(input_shape)
assert output_shape == input_shape
assert y.ndim == 2
assert y.numel() == 4
