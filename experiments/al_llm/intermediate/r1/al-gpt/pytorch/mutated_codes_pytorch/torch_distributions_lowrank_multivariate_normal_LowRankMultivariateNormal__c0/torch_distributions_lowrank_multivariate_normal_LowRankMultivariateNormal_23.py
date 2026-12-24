import torch
from torch.distributions import LowRankMultivariateNormal
torch.set_printoptions(precision=4)
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(
    loc=loc,
    cov_factor=cov_factor,
    cov_diag=cov_diag,
)
mode = dist.mode
assert torch.equal(mode, loc)
print(mode)
