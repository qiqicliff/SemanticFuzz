import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(4, requires_grad=True)
cov_factor = torch.randn(4, 2)
cov_diag = torch.ones(4) * 0.5
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample()
loss = sample.sum()
loss.backward()
print(loc.grad)
print(dist.covariance_matrix)
print(dist.precision_matrix)
print(dist.scale_tril)
