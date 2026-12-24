import torch
from torch.distributions import LowRankMultivariateNormal, MultivariateNormal
torch.manual_seed(0)
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
covariance = cov_factor @ cov_factor.T + torch.diag(cov_diag)
reference = MultivariateNormal(loc, covariance_matrix=covariance)
value = torch.tensor([0.5, 2.5, 3.2])
assert torch.allclose(dist.covariance_matrix, covarianceariance)
assert torch.allclose(dist.log_prob(value), reference.log_prob(value), atol=1e-5)
assert dist.event_shape == torch.Size([3])
