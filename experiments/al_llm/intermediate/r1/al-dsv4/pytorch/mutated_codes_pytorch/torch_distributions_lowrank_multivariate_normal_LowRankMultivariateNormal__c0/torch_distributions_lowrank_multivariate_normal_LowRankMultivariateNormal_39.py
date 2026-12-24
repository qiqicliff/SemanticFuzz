import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
assert entropy.dim() == 0
assert torch.isfinite(entropy)
print("loc:", loc)
print("cov_factor:", cov_factor)
print("cov_diag:", cov_diag)
print("entropy:", entropy.item())
