import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(2, 3)
cov_factor = torch.tensor([[[0.2], [0.1], [0.3]], [[0.4], [0.2], [0.1]]])
cov_diag = torch.ones(2, 3)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
samples = dist.rsample((4,))
assert samples.shape == torch.Size([4, 2, 3])
log_probs = dist.log_prob(samples)
assert log_probs.shape == torch.Size([4, 2])
assert torch.isfinite(log_probs).all()
assert dist.covariance_matrix.shape == torch.Size([2, 3, 3])
