import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]])
cov_factor = torch.tensor([[[0.2], [0.3], [0.4]], [[0.5], [0.1], [0.2]]])
cov_diag = torch.tensor([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
samples = dist.sample((4,))
assert samples.shape == (4, 2, 3)
log_probs = dist.log_prob(loc)
assert log_probs.shape == (2,)
assert torch.isfinite(log_probs).all()
