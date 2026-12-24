import torch
from torch.distributions import LowRankMultivariateNormal
import tempfile
import os

loc = torch.tensor([1.0, 2.0, 3.0])
cov_factor = torch.tensor([[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]])
cov_diag = torch.tensor([0.8, 0.9, 1.0])

with tempfile.NamedTemporaryFile() as tmp:
    torch.save({"loc": loc, "cov_factor": cov_factor, "cov_diag": cov_diag}, tmp.name)
    data = torch.load(tmp.name)

try:
    dist = LowRankMultivariateNormal(data["loc"], data["cov_factor"], data["cov_diag"])
    sample = dist.sample()
except Exception:
    pass
