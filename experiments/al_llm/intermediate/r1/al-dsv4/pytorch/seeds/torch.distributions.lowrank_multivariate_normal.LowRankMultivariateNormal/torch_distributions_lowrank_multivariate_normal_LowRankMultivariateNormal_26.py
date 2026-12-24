import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
cov_factor = torch.tensor([[0.2], [0.3], [0.4]], dtype=torch.float64)
cov_diag = torch.tensor([0.5, 0.6, 0.7], dtype=torch.float64)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mode = dist.mode
print(mode)
assert torch.equal(mode, loc)
print(dist.mean)
print(dist.variance)
print(dist.entropy())
print(dist.log_prob(loc))
