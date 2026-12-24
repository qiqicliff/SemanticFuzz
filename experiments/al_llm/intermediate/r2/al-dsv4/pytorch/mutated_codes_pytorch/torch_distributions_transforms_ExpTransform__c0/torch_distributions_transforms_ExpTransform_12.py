import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float32)
transform = ExpTransform(cache_size=1)
y = transform(x)
log_j = transform.log_abs_det_jacobian(x, y)
print("x:", x)
print("y:", y)
print("log_j:", log_j)
assert torch.allclose(log_j, x)
print("test passed")
print("done")
