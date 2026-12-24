import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]], requires_grad=True)
cov_diag = torch.tensor([0.8, 0.9, 1.0], requires_grad=True)

dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
sample = dist.sample()
log_prob = dist.log_prob(sample)

try:
    torch.autograd.backward(log_prob, retain_graph=True)
except Exception:
    pass
