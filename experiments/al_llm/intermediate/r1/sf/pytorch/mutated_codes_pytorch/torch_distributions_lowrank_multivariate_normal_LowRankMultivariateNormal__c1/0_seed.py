import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)

sample = dist.sample((10,))
assert sample.shape == torch.Size([10, 3])
assert sample.dtype == torch.float32

log_prob = dist.log_prob(sample)
assert log_prob.shape == torch.Size([10])
assert not torch.any(torch.isnan(log_prob))
assert torch.all(log_prob != float('-inf'))

mean = dist.mean
assert mean.shape == torch.Size([3])
assert torch.allclose(mean, loc, atol=1e-6)

cov = dist.covariance_matrix
assert cov.shape == torch.Size([3, 3])
assert torch.all(cov >= 0)

prec = dist.precision_matrix
assert prec.shape == torch.Size([3, 3])

# Verify that the distribution is not degenerate
try:
    dist2 = LowRankMultivariateNormal(loc, cov_factor, torch.zeros_like(cov_diag))
    assert False, "Should raise ValueError for zero cov_diag"
except ValueError:
    pass

try:
    dist3 = LowRankMultivariateNormal(loc, cov_factor, -cov_diag)
    assert False, "Should raise ValueError for negative cov_diag"
except ValueError:
    pass