import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(1)
loc = torch.zeros(2, 3)
cov_factor = torch.tensor([[[0.2], [0.3], [0.4]], [[0.1], [0.5], [0.2]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.sample((5,))
assert samples.shape == (5, 2, 3)
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
assert torch.isfinite(samples).all()
assert dist.log_prob(samples).shape == torch.Size([5, 2])
