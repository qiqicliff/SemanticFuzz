import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
assert entropy.shape == torch.Size([])
assert entropy.dtype == torch.float32
assert entropy > 0
