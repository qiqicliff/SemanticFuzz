import torch
from torch.distributions import LowRankMultivariateNormal, MultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, factor, diag)
value = torch.tensor([1.2, 1.8, 3.1])
result = dist.log_prob(value)
covariance = factor @ factor.T + torch.diag(diag)
reference = MultivariateNormal(loc, covariance_matrix=covariance)
assert result.ndim == 0
assert torch.allclose(result, reference.log_prob(value), atol=1e-5)
assert torch.isfinite(result)
