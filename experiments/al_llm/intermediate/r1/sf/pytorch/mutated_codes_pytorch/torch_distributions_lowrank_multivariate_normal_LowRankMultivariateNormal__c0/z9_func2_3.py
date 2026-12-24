import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
        sample = dist.sample()
except Exception:
    pass
