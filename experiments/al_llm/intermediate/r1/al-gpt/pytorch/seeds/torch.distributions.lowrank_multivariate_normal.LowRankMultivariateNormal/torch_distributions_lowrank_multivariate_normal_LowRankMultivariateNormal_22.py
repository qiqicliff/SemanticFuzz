import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, -1.0, 2.0])
cov_factor = torch.tensor([[[0.2], [0.4], [0.6]], [[0.3], [0.5], [0.7]]])
cov_diag = torch.tensor([[0.5, 0.6, 0.7], [0.8, 0.9, 1.0]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
mean = dist.mean
assert mean.shape == (2, 3)
assert torch.allclose(mean, loc.expand_as(mean))
assert torch.isfinite(mean).all()
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
assert torch.equal(dist.mean, mean)
