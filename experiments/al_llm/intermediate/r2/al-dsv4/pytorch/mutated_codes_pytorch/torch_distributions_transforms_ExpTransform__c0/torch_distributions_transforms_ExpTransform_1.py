import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([0.5, 1.5, 2.5])
transform = ExpTransform(cache_size=0)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
x_inv = transform.inv(y)
print(y)
print(log_det)
print(x_inv)
assert torch.allclose(x_inv, x)
assert torch.allclose(log_det, x)
print("inverse and logdet ok")
