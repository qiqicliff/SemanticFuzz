import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
cov_factor = torch.tensor([[[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]],
                           [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.0, 1.1, 1.2]])

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert torch.allclose(mean, loc)
print("batch mean:", mean)
print("batch mean shape:", mean.shape)
