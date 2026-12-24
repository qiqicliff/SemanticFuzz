import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample_shape = torch.Size([4])
samples = dist.rsample(sample_shape)
assert samples.shape == (4, 3)
assert torch.isfinite(samples).all()
log_probs = dist.log_prob(samples)
assert log_probs.shape == (4,)
print(samples)
