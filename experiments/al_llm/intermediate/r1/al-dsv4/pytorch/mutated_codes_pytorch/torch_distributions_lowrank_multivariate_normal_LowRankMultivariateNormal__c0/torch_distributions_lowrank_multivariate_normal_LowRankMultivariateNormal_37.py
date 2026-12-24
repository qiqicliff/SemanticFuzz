import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])
cov_factor = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]]])
cov_diag = torch.tensor([[1.0, 2.0, 3.0], [0.5, 0.5, 0.5]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample()
print(samples)
print(samples.shape)
print(dist.batch_shape)
print(dist.event_shape)
print(dist.log_prob(samples))
print(dist.entropy())
