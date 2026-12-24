import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.5, -0.5, 1.0])
cov_factor = torch.tensor([[0.4, 0.2], [0.1, 0.3], [0.5, 0.2]])
cov_diag = torch.tensor([0.6, 0.8, 1.1])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
values = torch.stack((loc, loc + 0.25, loc - 0.5))
log_probs = dist.log_prob(values)
assert log_probs.shape == (3,)
assert torch.isfinite(log_probs).all()
assert log_probs[0] > log_probs[1]
samples = dist.sample((7,))
assert samples.shape == (7, 3)
assert dist.log_prob(samples).shape == (7,)
