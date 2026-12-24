import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(7)
loc = torch.tensor([0.0, 1.0, 2.0])
factor = torch.tensor([[0.2], [0.4], [0.3]])
diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, factor, diag)
samples = dist.rsample((5,))
scores = dist.log_prob(samples)
assert dist.event_shape == torch.Size([3])
assert samples.shape == torch.Size([5, 3])
assert scores.shape == torch.Size([5])
assert torch.isfinite(samples).all()
assert torch.isfinite(scores).all()
