import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(2)
loc = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
cov_factor = torch.tensor([[0.5], [0.2], [0.3]], requires_grad=True)
cov_diag = torch.tensor([0.8, 0.9, 1.0], requires_grad=True)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample((2, 3))
assert sample.shape == (2, 3, 3)
sample.square().mean().backward()
assert loc.grad is not None
assert cov_factor.grad is not None
assert cov_diag.grad is not None
