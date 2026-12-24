import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(0)
loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.rsample()
assert sample.shape == loc.shape
assert torch.isfinite(sample).all()
assert torch.allclose(dist.mean, loc)
assert torch.isfinite(dist.log_prob(sample))
