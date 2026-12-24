import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([1.2, 2.1, 3.3])
log_prob = dist.log_prob(value)
print("log_prob:", log_prob)
print("mean:", dist.mean)
print("variance:", dist.variance)
sample = dist.sample()
print("sample:", sample)
