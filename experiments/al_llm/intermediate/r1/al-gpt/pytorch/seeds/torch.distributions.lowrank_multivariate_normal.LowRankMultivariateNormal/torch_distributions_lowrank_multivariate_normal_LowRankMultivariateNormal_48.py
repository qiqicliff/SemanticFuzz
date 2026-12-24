import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(1)
loc = torch.tensor([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]])
cov_factor = torch.tensor([[[0.5], [0.1], [0.3]], [[0.2], [0.4], [0.6]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample((4,))
assert sample.shape == (4, 2, 3)
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
assert torch.isfinite(dist.log_prob(sample)).all()
