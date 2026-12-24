import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.zeros(4)
cov_factor = torch.tensor([[1.0], [0.5], [0.2], [0.1]])
cov_diag = torch.ones(4)

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
mean = dist.mean
print(mean)
assert torch.equal(mean, loc)
assert mean.numel() == 4
assert dist.event_shape == torch.Size([4])
