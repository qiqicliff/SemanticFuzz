import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
cov_factor = torch.tensor([[[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]], [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.0, 0.8, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample()
print("batch_shape:", dist.batch_shape)
print("event_shape:", dist.event_shape)
print("mean:", dist.mean)
print("variance:", dist.variance)
print("sample shape:", samples.shape)
print(samples)
