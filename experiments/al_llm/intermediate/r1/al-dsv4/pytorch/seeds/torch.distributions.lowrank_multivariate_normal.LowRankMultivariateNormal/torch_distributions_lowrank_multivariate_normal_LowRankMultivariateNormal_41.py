import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(5)
cov_factor = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5], [0.2, 0.3], [0.4, 0.1]])
cov_diag = torch.ones(5)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
entropy = dist.entropy()
assert entropy.shape == torch.Size([])
assert torch.isfinite(entropy)
print("entropy:", entropy.item())
sample = dist.sample((3,))
assert sample.shape == torch.Size([3, 5])
print("sample shape:", sample.shape)
