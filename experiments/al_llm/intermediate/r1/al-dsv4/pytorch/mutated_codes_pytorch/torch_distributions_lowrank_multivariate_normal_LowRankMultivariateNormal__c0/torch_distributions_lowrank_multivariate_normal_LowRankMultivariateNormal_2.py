import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
cov_factor = torch.tensor([[[1.0], [0.5]], [[0.2], [0.3]]])
cov_diag = torch.tensor([[1.0, 1.0], [0.5, 0.5]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample((3,))
print(samples.shape)
print(dist.batch_shape)
print(dist.event_shape)
print(dist.log_prob(samples))
print(dist.covariance_matrix)
print(dist.variance)
