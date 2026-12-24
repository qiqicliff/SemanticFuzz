import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
variance = dist.variance
assert variance.shape == loc.shape
assert variance.dtype == loc.dtype
assert torch.all(variance > 0)
