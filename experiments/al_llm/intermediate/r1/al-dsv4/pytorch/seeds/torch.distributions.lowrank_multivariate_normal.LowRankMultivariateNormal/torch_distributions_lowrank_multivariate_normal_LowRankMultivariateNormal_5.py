import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 0.0, 0.0])
cov_factor = torch.tensor([[1.0], [0.5], [0.2]])
cov_diag = torch.tensor([0.5, 0.4, 0.3])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
x = torch.tensor([0.1, -0.2, 0.3])
lp = dist.log_prob(x)
rs = dist.rsample((3,))
print("mean:", dist.mean)
print("log_prob:", lp)
print("rsample shape:", rs.shape)
print("rsample:", rs)
