import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]])
cov_factor = torch.tensor([[[0.5], [0.2], [0.3]], [[0.1], [0.4], [0.6]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
assert torch.allclose(dist.mean, loc)
assert dist.covariance_matrix.shape == torch.Size([2, 3, 3])
values = loc + 0.1
log_probs = dist.log_prob(values)
assert log_probs.shape == torch.Size([2])
samples = dist.rsample((4,))
assert samples.shape == torch.Size([4, 2, 3])
assert torch.isfinite(samples).all()
