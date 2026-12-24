import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.zeros(3)
cov_factor = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
cov_diag = torch.ones(3)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=False)
values = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
log_probs = dist.log_prob(values)
print("shape:", log_probs.shape)
print("batch_log_probs:", log_probs)
print("mean:", log_probs.mean())
print("variance:", dist.variance)
print("has_grad:", log_probs.requires_grad)
