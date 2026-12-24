import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, -1.0]])
cov_factor = torch.tensor([[[0.2], [0.3], [0.4]], [[0.1], [0.5], [0.2]]])
cov_diag = torch.tensor([[1.0, 1.1, 0.9], [0.8, 1.2, 1.0]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample_shape = torch.Size([5])
samples = dist.rsample(sample_shape)
assert samples.shape == (5, 2, 3)
assert torch.isfinite(samples).all()
log_probs = dist.log_prob(samples)
assert log_probs.shape == (5, 2)
print(log_probs)
