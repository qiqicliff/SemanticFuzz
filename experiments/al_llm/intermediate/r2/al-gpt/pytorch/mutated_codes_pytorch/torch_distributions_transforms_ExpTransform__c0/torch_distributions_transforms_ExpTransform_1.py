import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([0.0, -2.0, 3.5], dtype=torch.float64)
transform = ExpTransform(cache_size=1)
y = transform(x)
actual = transform.log_abs_det_jacobian(x, y)
expected = x.clone()
assert actual.dtype == torch.float64
assert actual.shape == x.shape
assert torch.allclose(actual, expected)
assert torch.allclose(y.log(), x)
assert torch.isfinite(y).all()
print(actual)
