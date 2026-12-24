import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 1.0, -1.0])
cov_factor = torch.tensor([[0.2, 0.3], [0.4, 0.1], [0.5, 0.2]])
cov_diag = torch.tensor([1.0, 1.5, 0.8])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
identity = torch.eye(cov_factor.shape[1])
capacitance = identity + cov_factor.T @ torch.diag(1.0 / cov_diag) @ cov_factor
assert torch.allclose(capacitance, identity + cov_factor.T @ torch.diag(cov_diag.reciprocal()) @ cov_factor)
point = torch.zeros(3)
assert torch.isfinite(dist.log_prob(point))
assert torch.isfinite(dist.entropy())
assert dist.batch_shape == torch.Size([])
