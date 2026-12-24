import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(0)
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
samples = dist.rsample((5,))
assert samples.shape == torch.Size([5, 3])
assert torch.isfinite(samples).all()
assert torch.allclose(dist.mean, loc)
expected_variance = cov_factor.square().sum(dim=-1) + cov_diag
assert torch.allclose(dist.variance, expected_variance)
assert dist.batch_shape == torch.Size([])
