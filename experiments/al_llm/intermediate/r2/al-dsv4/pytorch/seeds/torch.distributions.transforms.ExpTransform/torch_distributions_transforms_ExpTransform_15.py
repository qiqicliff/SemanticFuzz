import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([-2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=3)
y = transform(x)
log_j = transform.log_abs_det_jacobian(x, y)
log_j_inv = transform.inv.log_abs_det_jacobian(y, x)
print("log_j:", log_j)
print("log_j_inv:", log_j_inv)
assert torch.allclose(log_j, x)
assert torch.allclose(log_j_inv, -x)
print("inverse jacobian test passed")
