import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 0.0])
cov_factor = torch.tensor([[0.6], [0.8]])
cov_diag = torch.tensor([1.2, 0.4])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
expanded = dist.expand((3,))
samples = expanded.sample((2,))
print(samples.shape)
print(expanded.batch_shape)
print(expanded.mean)
print(expanded.log_prob(samples))
print(expanded.entropy())
