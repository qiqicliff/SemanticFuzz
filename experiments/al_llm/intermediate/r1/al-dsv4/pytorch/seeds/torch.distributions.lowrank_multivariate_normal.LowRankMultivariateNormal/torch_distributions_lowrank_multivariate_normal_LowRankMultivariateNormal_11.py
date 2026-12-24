import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([0.0, 1.0, 2.0, 3.0])
cov_factor = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.8]])
cov_diag = torch.tensor([0.1, 0.2, 0.3, 0.4])

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
print("Entropy:", entropy)
print("Entropy shape:", entropy.shape)
print("Batch shape:", dist.batch_shape)
print("Event shape:", dist.event_shape)
