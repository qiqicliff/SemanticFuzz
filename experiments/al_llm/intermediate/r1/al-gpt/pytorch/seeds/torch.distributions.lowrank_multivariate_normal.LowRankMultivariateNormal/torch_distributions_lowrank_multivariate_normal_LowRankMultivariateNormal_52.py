import torch
from torch.distributions import LowRankMultivariateNormal

def test_batched_mean_matches_loc():
    loc = torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.0, 4.0]])
    cov_factor = torch.tensor([[[0.2], [0.3], [0.4]], [[0.5], [0.1], [0.6]]])
    cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
    dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
    mean = dist.mean
    torch.testing.assert_close(mean, loc)
    assert dist.batch_shape == torch.Size([2])
    assert dist.event_shape == torch.Size([3])
test_batched_mean_matches_loc()
