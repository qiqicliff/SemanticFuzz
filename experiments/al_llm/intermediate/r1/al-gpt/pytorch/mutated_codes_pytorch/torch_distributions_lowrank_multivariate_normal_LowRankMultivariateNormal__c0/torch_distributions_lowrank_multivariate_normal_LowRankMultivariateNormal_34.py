import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5], [0.2], [0.3]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
assert dist.support.check(loc).all()
sample = dist.sample()
assert sample.shape == torch.Size([3])
assert dist.support.check(sample).all()
assert torch.isfinite(dist.log_prob(sample))
assert torch.isfinite(dist.entropy())
assert torch.allclose(dist.covariance_matrix.diagonal(), dist.variance)
assert torch.allclose(dist.mean, loc)
