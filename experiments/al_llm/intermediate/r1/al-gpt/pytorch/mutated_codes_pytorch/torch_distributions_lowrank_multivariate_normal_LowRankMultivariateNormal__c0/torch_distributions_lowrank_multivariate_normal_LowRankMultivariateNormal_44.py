import torch
from torch.distributions import LowRankMultivariateNormal, MultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
factor = torch.tensor([[[0.2], [0.4], [0.3]], [[0.5], [0.1], [0.6]]])
diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, factor, diag)
value = torch.tensor([[0.1, 0.8, 2.2], [1.2, 1.9, 2.8]])
result = dist.log_prob(value)
covariance = factor @ factor.transpose(-1, -2) + torch.diag_embed(diag)
reference = MultivariateNormal(loc, covariance_matrix=covariance)
assert result.shape == torch.Size([2])
assert torch.allclose(result, reference.log_prob(value), atol=1e-5)
assert torch.isfinite(result).all()
