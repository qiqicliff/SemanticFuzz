import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(4)
cov_factor = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
cov_diag = torch.ones(4)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
mode = dist.mode
print(mode)
assert torch.equal(mode, loc)
print(dist.mean)
print(dist.variance)
print(dist.entropy())
print(dist.log_prob(loc))
