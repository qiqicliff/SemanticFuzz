import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(4)
loc = torch.tensor([1.0, -1.0])
cov_factor = torch.tensor([[0.5], [1.5]])
cov_diag = torch.tensor([0.7, 0.3])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
sample = dist.sample()
print(sample)
print(dist.covariance_matrix)
print(dist.log_prob(sample))
print(dist.entropy())
print(dist.mean)
