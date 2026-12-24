import torch
from torch.distributions import LowRankMultivariateNormal

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

try:
    dist1 = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
    cov_factor_t = torch.transpose(cov_factor, 0, 1)
    dist2 = LowRankMultivariateNormal(loc, cov_factor_t, cov_diag)
    
    assert dist1.mean.shape == dist2.mean.shape
    assert dist1.mean.dtype == dist2.mean.dtype
except Exception:
    pass
