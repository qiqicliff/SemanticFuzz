import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([1.2, 1.8, 3.1])
log_prob = dist.log_prob(value)
assert log_prob.shape == torch.Size([])
assert torch.isfinite(log_prob)
sample = dist.sample()
assert sample.shape == loc.shape
assert torch.isfinite(dist.log_prob(sample))
