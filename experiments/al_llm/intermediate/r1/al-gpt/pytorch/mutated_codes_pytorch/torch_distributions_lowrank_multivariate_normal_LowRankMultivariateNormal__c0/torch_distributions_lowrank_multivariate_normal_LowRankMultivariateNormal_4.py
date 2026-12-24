import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.rsample((5,))
assert samples.shape == (5, 3)
assert torch.isfinite(samples).all()
log_prob = dist.log_prob(loc)
assert log_prob.shape == torch.Size([])
assert torch.isfinite(log_prob)
expected_cov = cov_factor @ cov_factor.T + torch.diag(cov_diag)
assert torch.allclose(dist.covariance_matrix, expected_cov)
