import torch
from torch.distributions import LowRankMultivariateNormal

torch.manual_seed(1)
loc = torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], requires_grad=True)
cov_factor = torch.tensor([[[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]], [[0.1, 0.2], [0.3, 0.5], [0.4, 0.7]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 1.2, 1.3]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)

sample = dist.rsample((3,))
print(sample.shape)
print(sample.requires_grad)
print(dist.entropy().shape)
