import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([0.0, -1.0, 2.5, 3.0])
cov_factor = torch.tensor([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
cov_diag = torch.tensor([0.5, 0.6, 0.7, 0.8])

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert mean.shape == loc.shape
assert torch.allclose(mean, loc)
print("mean:", mean)
print("mean shape:", mean.shape)
