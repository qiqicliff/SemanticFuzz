import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]])
cov_factor = torch.tensor([[[0.1], [0.2], [0.3], [0.4]], [[0.4], [0.3], [0.2], [0.1]]])
cov_diag = torch.full((2, 4), 0.5)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert mean.shape == (2, 4)
assert torch.equal(mean, loc)
assert torch.isfinite(mean).all()
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([4])
assert torch.equal(dist.mean, loc)
