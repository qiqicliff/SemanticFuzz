import torch
from torch.distributions import LowRankMultivariateNormal
import torch.fx

def forward_fn(loc, cov_factor, cov_diag):
    dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
    return dist.sample()

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

try:
    traced = torch.fx.symbolic_trace(forward_fn)
    compiled_fn = torch.compile(traced)
    sample = compiled_fn(loc, cov_factor, cov_diag)
except Exception:
    pass
