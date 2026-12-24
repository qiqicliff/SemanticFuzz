import torch
from torch.distributions import LowRankMultivariateNormal

torch.manual_seed(2)
loc = torch.zeros(4, requires_grad=True)
cov_factor = torch.randn(4, 2)
cov_diag = torch.exp(torch.randn(4))
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)

sample = dist.rsample()
print(sample.shape)
print(dist.covariance_matrix.shape)
print(dist.variance.shape)
