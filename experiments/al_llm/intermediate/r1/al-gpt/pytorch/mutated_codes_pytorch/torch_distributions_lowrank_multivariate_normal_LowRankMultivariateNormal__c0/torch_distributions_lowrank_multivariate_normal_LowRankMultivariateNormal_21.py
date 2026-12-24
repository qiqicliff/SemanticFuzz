import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([-2.0, 0.5, 1.5, 3.0, 4.5], dtype=torch.float64)
cov_factor = torch.arange(10, dtype=torch.float64).reshape(5, 2) / 10
cov_diag = torch.linspace(0.4, 1.2, 5, dtype=torch.float64)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert mean.shape == (5,)
assert mean.dtype == torch.float64
assert torch.equal(mean, loc)
assert torch.isfinite(mean).all()
assert dist.batch_shape == torch.Size()
assert dist.event_shape == torch.Size([5])
