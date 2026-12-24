import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample((5,))
assert sample.shape == torch.Size([5, 3])
assert sample.dtype == torch.float32
assert not torch.isnan(sample).any()
assert not torch.isinf(sample).any()
log_prob = dist.log_prob(sample[0])
assert not torch.isnan(log_prob)
assert not torch.isinf(log_prob)
