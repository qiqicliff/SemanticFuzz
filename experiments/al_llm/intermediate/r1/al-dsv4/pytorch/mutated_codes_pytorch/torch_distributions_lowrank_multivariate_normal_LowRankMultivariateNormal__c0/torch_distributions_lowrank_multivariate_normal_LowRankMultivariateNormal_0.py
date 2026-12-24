import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(1)
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.sample()
print(sample)
print(dist.mean)
print(dist.variance)
print(dist.covariance_matrix)
print(dist.log_prob(sample))
