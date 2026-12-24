import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.0, 1.0], [-1.0, 2.0]], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
assert y.shape == (2, 2)
assert torch.allclose(y, x.exp())
assert torch.allclose(log_det, x)
assert torch.all(y > 0)
assert torch.isfinite(log_det).all()
print(log_det)
