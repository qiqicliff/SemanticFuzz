import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([0.5, -0.5], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
inverse = transform.inv
assert inverse.inv is transform
forward = transform(x)
backward = inverse(forward)
assert torch.allclose(backward, x)
assert torch.allclose(forward, torch.exp(x))
assert inverse.event_dim == transform.event_dim
assert inverse.sign == transform.sign
