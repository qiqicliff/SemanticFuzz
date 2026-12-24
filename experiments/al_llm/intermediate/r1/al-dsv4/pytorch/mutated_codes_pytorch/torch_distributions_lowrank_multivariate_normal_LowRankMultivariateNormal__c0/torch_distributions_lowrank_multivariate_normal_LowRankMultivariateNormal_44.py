import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
cov_factor = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
cov_diag = torch.tensor([1.0, 1.0, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=True)
values = torch.tensor([[0.1, 0.2, 0.3], [1.1, 1.2, 1.3]])
log_probs = dist.log_prob(values)
print(log_probs)
print("batch_shape:", dist.batch_shape)
print("event_shape:", dist.event_shape)
sample = dist.sample()
print("sample:", sample)
