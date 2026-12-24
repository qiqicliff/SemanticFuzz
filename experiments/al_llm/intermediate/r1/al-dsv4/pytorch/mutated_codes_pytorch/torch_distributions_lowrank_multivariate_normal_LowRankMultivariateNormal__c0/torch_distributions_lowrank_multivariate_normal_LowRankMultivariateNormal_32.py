import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
cov_factor = torch.tensor([[[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]], [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
cov_diag = torch.tensor([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample()
print(samples.shape)
print(dist.batch_shape, dist.event_shape)
print(dist.log_prob(samples))
print(dist.covariance_matrix)
print(dist.variance)
print(dist.rsample((3,)).shape)
