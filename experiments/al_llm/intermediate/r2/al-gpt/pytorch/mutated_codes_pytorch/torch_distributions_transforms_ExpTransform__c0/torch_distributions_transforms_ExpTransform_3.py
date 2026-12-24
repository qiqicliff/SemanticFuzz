import torch
from torch.distributions.transforms import ExpTransform
x = torch.linspace(-3.0, 3.0, 7, dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
recovered = transform.inv(y)
logdet = transform.log_abs_det_jacobian(x, y)
assert torch.allclose(recovered, x)
assert torch.allclose(logdet, x)
assert torch.allclose(logdet, torch.log(y))
assert torch.isfinite(logdet).all()
assert y.min() > 0
print(logdet)
