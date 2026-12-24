import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([1.5, 2.5, 3.5])
log_prob = dist.log_prob(value)
print("log_prob:", log_prob.item())
sample = dist.sample()
print("sample:", sample)
print("sample_log_prob:", dist.log_prob(sample).item())
print("sample_shape:", sample.shape)
