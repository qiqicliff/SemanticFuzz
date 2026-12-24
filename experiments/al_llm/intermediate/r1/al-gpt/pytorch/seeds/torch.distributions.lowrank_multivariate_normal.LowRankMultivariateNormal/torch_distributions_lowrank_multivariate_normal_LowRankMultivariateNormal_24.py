import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
cov_factor = torch.tensor([[[0.5], [0.2]], [[0.3], [0.4]]])
cov_diag = torch.tensor([[0.7, 0.8], [0.9, 1.1]])
dist = LowRankMultivariateNormal(
    loc=loc,
    cov_factor=cov_factor,
    cov_diag=cov_diag,
)
mode = dist.mode
assert torch.equal(mode, loc)
print(mode)
