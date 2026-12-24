import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64)
transform = ExpTransform(cache_size=0)
y = transform(x)
log_j = transform.log_abs_det_jacobian(x, y)
print("log_j shape:", log_j.shape)
print("log_j:", log_j)
assert log_j.shape == x.shape
assert torch.allclose(log_j, x)
print("2D test passed")
print("done")
