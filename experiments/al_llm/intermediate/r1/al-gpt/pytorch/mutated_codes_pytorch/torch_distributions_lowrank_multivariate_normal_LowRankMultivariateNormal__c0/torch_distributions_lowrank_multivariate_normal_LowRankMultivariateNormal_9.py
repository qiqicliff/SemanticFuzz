import torch
from torch.distributions import LowRankMultivariateNormal, Independent, Normal
loc = torch.tensor([0.0, 1.0, -1.0, 2.0])
cov_factor = torch.zeros((4, 1))
cov_diag = torch.tensor([0.5, 0.8, 1.2, 1.5])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
assert entropy.shape == torch.Size([])
expected = Independent(Normal(loc, torch.sqrt(cov_diag)), 1).entropy()
assert torch.isfinite(entropy)
torch.testing.assert_close(entropy, expected)
assert entropy > 0
assert dist.event_shape == torch.Size([4])
