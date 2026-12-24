import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 0.5, -0.5], requires_grad=True)
cov_factor = torch.tensor([[0.2], [0.3], [0.1]], requires_grad=True)
cov_diag = torch.tensor([0.8, 1.0, 1.2], requires_grad=True)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
point = torch.tensor([0.1, 0.4, -0.2])
loss = -dist.log_prob(point)
loss.backward()
assert loc.grad is not None
assert cov_factor.grad is not None
assert cov_diag.grad is not None
assert all(torch.isfinite(grad).all() for grad in (loc.grad, cov_factor.grad, cov_diag.grad))
