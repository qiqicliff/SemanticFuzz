import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-3.0, -0.5, 0.5, 3.0], dtype=torch.float64)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
assert torch.allclose(y, x.exp())
assert torch.allclose(log_det, x)
assert torch.all(y > 0)
assert y.dtype == torch.float64
assert log_det.shape == (4,)
print(log_det)
