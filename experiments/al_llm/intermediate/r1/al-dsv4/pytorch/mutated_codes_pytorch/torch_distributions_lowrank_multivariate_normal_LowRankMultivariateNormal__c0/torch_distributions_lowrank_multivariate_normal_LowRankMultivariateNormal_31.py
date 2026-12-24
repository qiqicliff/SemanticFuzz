import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample((5,))
print(samples.shape)
print(dist.mean)
print(dist.covariance_matrix)
print(dist.log_prob(samples))
print(dist.entropy())
print(dist.variance)
