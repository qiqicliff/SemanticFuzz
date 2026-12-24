import torch
import math

log_p = torch.tensor([-20.0, -40.0, -80.0])
log_q = torch.tensor([-21.0, -42.0, -79.0])
combined = torch.logaddexp(log_p, log_q)
direct = torch.log(torch.exp(log_p) + torch.exp(log_q))
assert torch.allclose(combined, direct, atol=1e-6)
assert torch.isfinite(combined).all()
assert (combined > log_p).all()
assert (combined > log_q).all()
assert combined.shape == log_p.shape
assert torch.allclose(combined, torch.logaddexp(log_q, log_p))
assert torch.all(combined <= torch.maximum(log_p, log_q) + math.log(2))
assert torch.all(combined >= torch.maximum(log_p, log_q))
normalized = combined - torch.logsumexp(combined, dim=0)
assert torch.isfinite(normalized).all()
assert torch.all(normalized <= 0)
print(normalized)
