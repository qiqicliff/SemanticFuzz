import torch
from torch.distributions import LowRankMultivariateNormal, MultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, -1.0, 0.5]])
cov_factor = torch.tensor([[[0.3, 0.1], [0.2, 0.4], [0.1, 0.2]], [[0.2, 0.3], [0.1, 0.2], [0.4, 0.1]]])
cov_diag = torch.tensor([[0.7, 0.8, 0.9], [0.6, 1.0, 0.8]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
covariance = cov_factor @ cov_factor.transpose(-1, -2) + torch.diag_embed(cov_diag)
reference = MultivariateNormal(loc, covariance_matrix=covariance)
assert torch.allclose(dist.covariance_matrix, covarianceariance)
assert torch.allclose(dist.entropy(), reference.entropy(), atol=1e-5)
value = loc + 0.25
assert torch.allclose(dist.log_prob(value), reference.log_prob(value), atol=1e-5)
assert dist.event_shape == torch.Size([3])
