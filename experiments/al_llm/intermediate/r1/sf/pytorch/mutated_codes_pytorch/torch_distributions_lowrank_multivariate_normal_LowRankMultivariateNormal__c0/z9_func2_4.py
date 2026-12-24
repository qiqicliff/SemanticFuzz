import torch
from torch.distributions import LowRankMultivariateNormal
import torch.nn.functional as F

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag_raw = torch.tensor([0.1, 0.2, 0.3])

try:
    cov_diag = torch.clamp(F.softmax(cov_diag_raw, dim=-1), min=1e-4, max=0.99)
    dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
    sample = dist.sample()
except Exception:
    pass
