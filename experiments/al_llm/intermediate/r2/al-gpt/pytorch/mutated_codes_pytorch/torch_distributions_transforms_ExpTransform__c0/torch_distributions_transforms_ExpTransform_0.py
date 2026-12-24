import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
logdet = transform.log_abs_det_jacobian(x, y)
expected = x
assert torch.allclose(logdet, expected)
assert torch.allclose(y, torch.exp(x))
assert torch.isfinite(logdet).all()
assert y.shape == x.shape
print(logdet)
