import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 1.0, -1.0, 2.0])
cov_factor = torch.tensor([[0.2, 0.1], [0.3, 0.4], [0.1, 0.5], [0.6, 0.2]])
cov_diag = torch.tensor([1.0, 0.8, 1.2, 0.9])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample_shape = torch.Size([2, 3])
samples = dist.rsample(sample_shape)
assert samples.shape == (2, 3, 4)
assert torch.isfinite(samples).all()
log_probs = dist.log_prob(samples)
assert log_probs.shape == (2, 3)
print(log_probs)
