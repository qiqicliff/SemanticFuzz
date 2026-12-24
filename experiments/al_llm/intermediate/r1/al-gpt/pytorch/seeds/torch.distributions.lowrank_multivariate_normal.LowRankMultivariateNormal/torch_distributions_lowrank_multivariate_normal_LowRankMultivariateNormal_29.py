import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, -1.0, 2.0, 1.0])
cov_factor = torch.tensor([[0.3, 0.1], [0.2, 0.4], [0.5, 0.2], [0.1, 0.6]])
cov_diag = torch.tensor([0.5, 0.7, 0.9, 1.1])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=False)
expanded = dist.expand((3,))
print("expanded_batch_shape:", expanded.batch_shape)
print("variance:", expanded.variance)
sample = expanded.rsample()
print("sample_shape:", sample.shape)
print("log_prob:", expanded.log_prob(sample))
print("entropy:", expanded.entropy())
