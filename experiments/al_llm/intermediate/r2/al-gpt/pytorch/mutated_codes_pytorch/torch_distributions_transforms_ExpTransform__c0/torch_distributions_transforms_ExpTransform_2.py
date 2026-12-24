import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.2, -0.4], [1.5, 2.0]], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
logdet = transform.log_abs_det_jacobian(x, y)
assert logdet.shape == x.shape
assert torch.allclose(logdet, x)
assert torch.allclose(y, torch.exp(x))
assert torch.allclose(torch.log(y), x)
assert (y > 0).all()
print(logdet)
