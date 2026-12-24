import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.zeros(4)
cov_factor = torch.tensor([[1.0], [0.5], [0.2], [0.1]])
cov_diag = torch.ones(4)

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
samples = dist.sample((2, 3))
print(samples.shape)
print(dist.log_prob(samples).shape)
print(dist.covariance_matrix)
print(dist.scale_tril)
print(dist.entropy())
print(dist.rsample())
