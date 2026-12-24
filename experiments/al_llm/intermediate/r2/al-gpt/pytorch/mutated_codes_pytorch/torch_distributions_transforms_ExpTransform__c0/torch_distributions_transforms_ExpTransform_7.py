import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([0.0, 0.1, 1.0, 3.0], dtype=torch.float32)
transform = ExpTransform(cache_size=2)
y = transform(x)
expected = torch.tensor([1.0, 1.1051709, 2.7182817, 20.085537])
assert torch.allclose(y, expected, atol=1e-5)
assert torch.all(y >= 1.0)
assert y.shape == x.shape
assert torch.allclose(transform.inv(y), x)
assert torch.allclose(transform.log_abs_det_jacobian(x, y), x)
