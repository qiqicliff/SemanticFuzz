import torch

log_a = torch.tensor([-3.0, -5.0, -7.0, -9.0], dtype=torch.float64)
log_b = torch.tensor([-4.0, -4.0, -8.0, -8.0], dtype=torch.float64)
merged = torch.logaddexp(log_a, log_b)
assert merged.dtype == torch.float64
assert merged.shape == log_a.shape
assert torch.isfinite(merged).all()
assert torch.all(merged > torch.maximum(log_a, log_b))
assert torch.all(merged < torch.maximum(log_a, log_b) + 1.0)
assert torch.allclose(torch.logaddexp(log_a, log_b), torch.logaddexp(log_b, log_a))
assert torch.allclose(torch.logaddexp(log_a, log_b), merged)
assert torch.all(merged < 0)
assert torch.all(torch.exp(merged) < 1)
assert torch.all(torch.exp(merged) > 0)
assert merged.device == log_a.device
assert merged.numel() == 4
assert torch.all(merged[:2] > merged[2:])
assert torch.allclose(torch.logaddexp(log_a[0], log_b[0]), merged[0])
assert torch.allclose(torch.logaddexp(log_a[3], log_b[3]), merged[3])
print(merged)
