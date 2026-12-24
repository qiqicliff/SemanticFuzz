import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
cov_factor = torch.tensor([[0.4, 0.1], [0.2, 0.3], [0.1, 0.5]], requires_grad=True)
cov_diag = torch.tensor([0.8, 0.9, 1.0], requires_grad=True)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([0.2, 1.8, 3.5])
loss = -dist.log_prob(value)
loss.backward()
assert loc.grad is not None
assert cov_factor.grad is not None
assert cov_diag.grad is not None
assert all(torch.isfinite(gradient).all() for gradient in (loc.grad, cov_factor.grad, cov_diag.grad))
