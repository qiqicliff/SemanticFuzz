import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([3.0, -2.0, 1.5])
cov_factor = torch.tensor([[0.4], [-0.2], [0.7]])
cov_diag = torch.tensor([1.2, 0.5, 0.9])
dist = LowRankMultivariateNormal(
    loc=loc,
    cov_factor=cov_factor,
    cov_diag=cov_diag,
)
mode = dist.mode
assert torch.equal(mode, loc)
print(mode)
