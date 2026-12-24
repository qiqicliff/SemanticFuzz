import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(4)
cov_factor = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
cov_diag = torch.tensor([0.5, 0.5, 0.5, 0.5])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([0.0, 0.0, 0.0, 0.0])
lp = dist.log_prob(value)
print("log_prob:", lp)
print("covariance_matrix:", dist.covariance_matrix)
print("entropy:", dist.entropy())
sample = dist.sample()
print("sample:", sample)
