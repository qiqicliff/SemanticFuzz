import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
variance = dist.variance
stddev = dist.stddev
print("variance:", variance)
print("stddev:", stddev)
sample = dist.sample()
print("sample:", sample)
print("log_prob:", dist.log_prob(sample))
