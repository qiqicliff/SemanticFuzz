import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor(0.5, dtype=torch.float32)
transform = ExpTransform(cache_size=2)
y = transform(x)
log_j = transform.log_abs_det_jacobian(x, y)
inv_y = transform.inv(y)
print("log_j:", log_j)
print("inv(y):", inv_y)
assert torch.allclose(log_j, x)
assert torch.allclose(inv_y, x)
print("scalar test passed")
