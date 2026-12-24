import torch
from torch.distributions import LowRankMultivariateNormal, MultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, -1.0]])
cov_factor = torch.tensor([[[0.4], [0.2], [0.3]], [[0.1], [0.5], [0.2]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
assert entropy.shape == torch.Size([2])
assert torch.isfinite(entropy).all()
covariance = cov_factor @ cov_factor.transpose(-1, -2) + torch.diag_embed(cov_diag)
expected = MultivariateNormal(loc, covariance_matrix=covariance).entropy()
torch.testing.assert_close(entropy, expected)
assert torch.all(entropy > 0)
