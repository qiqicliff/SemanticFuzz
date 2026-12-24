import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(3)
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
expected_cov = cov_factor @ cov_factor.T + torch.diag(cov_diag)
assert torch.allclose(dist.covariance_matrix, expected_cov)
samples = dist.rsample((8,))
assert samples.shape == (8, 3)
log_probs = dist.log_prob(samples)
assert log_probs.shape == (8,)
