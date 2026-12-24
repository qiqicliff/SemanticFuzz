import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 0.0, 0.0])
cov_factor = torch.tensor([[1.0], [0.5], [0.2]])
cov_diag = torch.tensor([0.5, 0.6, 0.7])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
assert torch.isfinite(entropy)
cov_matrix = dist.covariance_matrix
print("covariance_matrix:", cov_matrix)
print("entropy:", entropy.item())
assert cov_matrix.shape == torch.Size([3, 3])
assert torch.allclose(cov_matrix, cov_matrix.T)
