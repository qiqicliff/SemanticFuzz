import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
y.sum().backward()
print("y:", y)
print("log_det:", log_det)
print("x.grad:", x.grad)
assert torch.allclose(x.grad, torch.exp(x))
assert torch.allclose(log_det, x.detach())
print("gradient and logdet ok")
