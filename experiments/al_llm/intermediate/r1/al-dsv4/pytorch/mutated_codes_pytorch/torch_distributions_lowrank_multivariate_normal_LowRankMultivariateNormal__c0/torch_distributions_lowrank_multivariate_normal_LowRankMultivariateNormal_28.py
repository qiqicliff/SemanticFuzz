import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(0)
loc = torch.zeros(4)
cov_factor = torch.tensor([[1.0], [0.5], [0.2], [0.1]])
cov_diag = torch.ones(4)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
print("variance:", dist.variance)
print("stddev:", dist.stddev)
sample = dist.sample((3,))
print("sample shape:", sample.shape)
print("log_prob:", dist.log_prob(sample))
print("entropy:", dist.entropy())
