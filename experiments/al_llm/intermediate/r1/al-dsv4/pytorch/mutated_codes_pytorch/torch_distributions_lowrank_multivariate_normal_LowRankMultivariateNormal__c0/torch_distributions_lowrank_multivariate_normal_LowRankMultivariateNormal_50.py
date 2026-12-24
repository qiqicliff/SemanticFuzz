import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([0.0, 0.0, 0.0])
cov_factor = torch.tensor([[1.0], [2.0], [3.0]])
cov_diag = torch.tensor([0.1, 0.2, 0.3])

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample((1000,))
print(sample.mean(dim=0))
print(sample.std(dim=0))
print(dist.covariance_matrix)
print(dist.variance)
print(dist.entropy())
print(dist.log_prob(sample[:3]))
