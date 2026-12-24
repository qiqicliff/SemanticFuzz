import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert torch.equal(mean, loc)
assert mean.dtype == torch.float32
assert mean.shape == (3,)
assert torch.isfinite(mean).all()
assert torch.allclose(dist.mean, loc)
assert dist.batch_shape == torch.Size()
