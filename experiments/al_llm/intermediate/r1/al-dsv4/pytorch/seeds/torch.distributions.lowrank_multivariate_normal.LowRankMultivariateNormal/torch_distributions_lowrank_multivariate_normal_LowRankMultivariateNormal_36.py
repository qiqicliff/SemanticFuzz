import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(3)
cov_factor = torch.tensor([[1.0], [2.0], [3.0]])
cov_diag = torch.tensor([0.5, 0.6, 0.7])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
z = dist.rsample((10,))
print(z.shape)
print(dist.log_prob(z).shape)
print(dist.support)
print(dist.has_rsample)
print(dist.arg_constraints)
print(dist.variance)
