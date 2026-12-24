import torch
from torch.distributions.transforms import ExpTransform
x = torch.linspace(-2.0, 2.0, steps=5)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
recovered = transform.inv(y)
assert torch.allclose(log_det, x)
assert torch.allclose(recovered, x)
assert torch.all(y > 0)
assert torch.isfinite(log_det).all()
print(log_det)
