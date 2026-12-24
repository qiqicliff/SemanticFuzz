import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 1.0, -1.0])
cov_factor = torch.tensor([[0.2, 0.1], [0.3, 0.5], [0.4, 0.2]])
cov_diag = torch.tensor([0.7, 0.8, 0.9])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
expected_cov = cov_factor @ cov_factor.T + torch.diag(cov_diag)
assert torch.allclose(dist.covariance_matrix, expected_cov)
assert torch.allclose(dist.variance, expected_cov.diagonal())
entropy = dist.entropy()
assert entropy.shape == torch.Size([])
assert torch.isfinite(entropy)
assert torch.isfinite(dist.log_prob(torch.zeros(3)))
assert torch.all(dist.variance > 0)
