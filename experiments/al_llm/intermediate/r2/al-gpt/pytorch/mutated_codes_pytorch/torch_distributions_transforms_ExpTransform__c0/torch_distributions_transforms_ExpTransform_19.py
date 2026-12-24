import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.25, -1.25], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
inverse = transform.inv
assert inverse.inv is transform
values = transform(x)
round_trip = inverse(values)
assert torch.allclose(round_trip, x)
assert torch.all(values > 0)
assert torch.allclose(values.log(), x)
assert inverse.inv is transform
