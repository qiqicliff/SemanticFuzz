import torch
from torch.distributions import LowRankMultivariateNormal

def test_float64_mean_matches_loc():
    loc = torch.tensor([0.25, -1.5, 4.0], dtype=torch.float64)
    cov_factor = torch.tensor([[0.1, 0.3], [0.4, 0.2], [0.5, 0.6]], dtype=torch.float64)
    cov_diag = torch.tensor([0.7, 0.8, 0.9], dtype=torch.float64)
    dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
    mean = dist.mean
    torch.testing.assert_close(mean, loc)
    assert mean.dtype == torch.float64
    assert mean.shape == torch.Size([3])
test_float64_mean_matches_loc
