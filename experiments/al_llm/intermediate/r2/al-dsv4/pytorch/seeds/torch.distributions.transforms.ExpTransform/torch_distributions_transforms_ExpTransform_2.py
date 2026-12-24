import torch
from torch.distributions.transforms import ExpTransform
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
transform = ExpTransform(cache_size=2)
y = transform(x)
log_det = transform.log_abs_det_jacobian(x, y)
expected = x
assert torch.allclose(log_det, expected)
assert torch.allclose(y, torch.exp(x))
print("2D logdet:", log_det)
print("y:", y)
print("all assertions passed")
