import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(0)
loc = torch.tensor([0.0, 0.0, 0.0])
cov_factor = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
cov_diag = torch.tensor([0.1, 0.2, 0.3])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample()
print(sample.shape)
print(dist.log_prob(sample))
print(dist.covariance_matrix)
print(dist.entropy())
print(dist.covariance_matrix.det())
