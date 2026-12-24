import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 0.0])
cov_factor = torch.tensor([[1.0], [2.0]])
cov_diag = torch.tensor([0.1, 0.2])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.rsample((1000,))
log_probs = dist.log_prob(samples)
print("sample_shape:", samples.shape)
print("empirical_mean:", samples.mean(dim=0))
print("empirical_var:", samples.var(dim=0))
print("mean_log_prob:", log_probs.mean().item())
print("expected_mean:", loc)
