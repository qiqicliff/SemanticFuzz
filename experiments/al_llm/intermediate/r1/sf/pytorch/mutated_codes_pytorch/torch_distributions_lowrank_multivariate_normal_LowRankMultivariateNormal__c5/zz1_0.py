import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert mean.shape == loc.shape
assert mean.dtype == loc.dtype
assert torch.allclose(mean, loc, atol=1e-06)
