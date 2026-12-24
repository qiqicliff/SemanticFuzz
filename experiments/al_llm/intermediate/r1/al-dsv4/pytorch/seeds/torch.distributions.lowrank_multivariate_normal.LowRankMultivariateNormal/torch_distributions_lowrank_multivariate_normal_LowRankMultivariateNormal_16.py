import torch
from torch.distributions import LowRankMultivariateNormal

torch.manual_seed(0)
loc = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
cov_factor = torch.tensor([[0.5], [0.2], [0.3]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)

sample = dist.rsample((4,))
print(sample.shape)
print(sample.requires_grad)
print(dist.log_prob(sample).shape)
