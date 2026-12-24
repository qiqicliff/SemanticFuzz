import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 1.0])
cov_factor = torch.tensor([[1.0], [2.0]])
cov_diag = torch.tensor([1.0, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
samples = dist.sample((5,))
log_probs = dist.log_prob(samples)
print(log_probs)
print(samples.shape)
print(dist.batch_shape)
print(dist.event_shape)
print("entropy:", dist.entropy())
