import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.2, -0.3, 1.1], requires_grad=True)
cov_factor = torch.tensor([[0.4, 0.1], [0.2, 0.5], [0.3, 0.2]], requires_grad=True)
cov_diag = torch.tensor([0.7, 0.8, 1.2], requires_grad=True)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
entropy.backward()
assert entropy.ndim == 0
assert torch.isfinite(entropy)
assert cov_factor.grad is not None
assert torch.isfinite(cov_factor.grad).all()
assert cov_diag.grad is not None
assert torch.isfinite(cov_diag.grad).all()
