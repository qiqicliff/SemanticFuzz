import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(4, dtype=torch.float64)
cov_factor = torch.zeros((4, 1), dtype=torch.float64)
cov_diag = torch.tensor([0.5, 0.8, 1.2, 1.5], dtype=torch.float64)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
expected = torch.distributions.MultivariateNormal(loc, covariance_matrix=torch.diag(cov_diag)).entropy()
assert entropy.shape == torch.Size()
assert entropy.dtype == torch.float64
assert torch.isfinite(entropy)
assert torch.allclose(entropy, expected)
assert dist.event_shape == torch.Size([4])
assert dist.batch_shape == torch.Size()
