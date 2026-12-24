import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(7)
loc = torch.tensor([0.0, 0.0, 0.0, 0.0])
cov_factor = torch.randn(4, 3)
cov_diag = torch.exp(torch.randn(4))
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
print("variance:", dist.variance)
print("stddev:", dist.stddev)
sample = dist.sample((5,))
print("sample shape:", sample.shape)
print("log_prob:", dist.log_prob(sample))
print("covariance_matrix:", dist.covariance_matrix)
