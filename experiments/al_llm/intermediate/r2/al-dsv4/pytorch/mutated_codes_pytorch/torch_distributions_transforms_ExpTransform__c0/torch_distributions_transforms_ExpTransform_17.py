import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
transform = ExpTransform(cache_size=0)
y = transform(x)
log_jac = transform.log_abs_det_jacobian(x, y)
expected_log_jac = x
assert torch.allclose(log_jac, expected_log_jac)
print("y shape:", y.shape)
print("log_jac:", log_jac)
print("expected_log_jac:", expected_log_jac)
print("done")
