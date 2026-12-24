import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(123)
loc = torch.tensor([2.0, -0.5])
cov_factor = torch.tensor([[0.0], [0.0]])
cov_diag = torch.tensor([0.25, 1.5])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
print("mean:", dist.mean)
print("variance:", dist.variance)
print("stddev:", dist.stddev)
print("covariance_matrix:", dist.covariance_matrix)
samples = dist.sample((3,))
print("samples:", samples)
print("log_prob:", dist.log_prob(samples[0]))
