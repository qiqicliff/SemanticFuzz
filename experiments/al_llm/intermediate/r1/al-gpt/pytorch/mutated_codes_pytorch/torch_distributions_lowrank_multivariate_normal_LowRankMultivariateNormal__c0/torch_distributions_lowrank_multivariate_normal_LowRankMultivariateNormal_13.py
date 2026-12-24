import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([0.0, 1.0, -1.0], dtype=torch.float64)
cov_factor = torch.tensor([[0.3, 0.1], [0.2, 0.5], [0.4, 0.2]], dtype=torch.float64)
cov_diag = torch.tensor([0.7, 1.2, 0.9], dtype=torch.float64)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag, validate_args=False)
value = torch.tensor([0.2, 0.9, -0.7], dtype=torch.float64)
log_prob = dist.log_prob(value)
assert log_prob.ndim == 0
assert torch.isfinite(log_prob)
assert dist.event_shape == torch.Size([3])
assert dist.batch_shape == torch.Size([])
assert torch.isfinite(dist.entropy())
