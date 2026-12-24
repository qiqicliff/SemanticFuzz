import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[1.0, 2.0, 3.0], [0.0, -1.0, 2.0]])
cov_factor = torch.tensor([[[0.5], [0.2], [0.3]], [[0.1], [0.4], [0.6]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([[1.2, 1.8, 3.1], [0.2, -0.9, 1.7]])
log_probs = dist.log_prob(value)
assert log_probs.shape == (2,)
assert torch.isfinite(log_probs).all()
samples = dist.rsample((5,))
assert samples.shape == (5, 2, 3)
assert torch.isfinite(dist.log_prob(samples)).all()
