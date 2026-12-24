import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

try:
    loc_norm = loc / torch.linalg.norm(loc)
    loc_scaled = loc_norm * 2.0
    loc_shifted = loc_scaled + 0.5
    dist = LowRankMultivariateNormal(loc_shifted, cov_factor, cov_diag)
    sample = dist.sample()
except Exception:
    pass
