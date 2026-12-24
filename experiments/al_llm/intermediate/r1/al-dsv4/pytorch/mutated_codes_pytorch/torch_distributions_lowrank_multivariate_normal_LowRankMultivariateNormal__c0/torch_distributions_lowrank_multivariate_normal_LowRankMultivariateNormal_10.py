import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([0.0, 0.0], dtype=torch.float64)
cov_factor = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
cov_diag = torch.tensor([0.5, 0.5], dtype=torch.float64)

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=False)
entropy = dist.entropy()
print("Entropy:", entropy)
print("dtype:", entropy.dtype)
print("Shape:", entropy.shape)
print("Variance:", dist.variance)
