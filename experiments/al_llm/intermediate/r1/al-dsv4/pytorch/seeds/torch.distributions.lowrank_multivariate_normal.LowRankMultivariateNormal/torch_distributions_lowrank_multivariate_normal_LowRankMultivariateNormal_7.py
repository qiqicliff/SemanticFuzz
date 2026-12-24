import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, -1.0, 2.0])
cov_factor = torch.tensor([[0.2], [0.3], [0.4]])
cov_diag = torch.tensor([0.5, 0.6, 0.7])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
cov = dist.covariance_matrix
print("covariance_matrix:", cov)
print("variance:", dist.variance)
print("entropy:", dist.entropy())
x = dist.sample((2,))
print("sample shape:", x.shape)
print("log_prob:", dist.log_prob(x))
