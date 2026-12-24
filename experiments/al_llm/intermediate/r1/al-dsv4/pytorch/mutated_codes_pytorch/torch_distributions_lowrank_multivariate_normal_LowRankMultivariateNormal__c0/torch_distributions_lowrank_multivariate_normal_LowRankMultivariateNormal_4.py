import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample((4, 2))
print("sample shape:", samples.shape)
print("mean:", dist.mean)
print("variance:", dist.variance)
print("covariance_matrix:", dist.covariance_matrix)
print("entropy:", dist.entropy())
print(samples)
