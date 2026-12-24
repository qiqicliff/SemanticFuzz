import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
factor = torch.tensor([[0.2], [0.4], [0.3]], requires_grad=True)
diag = torch.tensor([0.8, 0.9, 1.0], requires_grad=True)
dist = LowRankMultivariateNormal(loc, factor, diag)
value = torch.tensor([0.1, 0.8, 2.2])
score = dist.log_prob(value)
(-score).backward()
assert score.ndim == 0
assert loc.grad is not None
assert factor.grad is not None
assert diag.grad is not None
assert torch.isfinite(loc.grad).all()
