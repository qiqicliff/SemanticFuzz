import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[0.0, 1.0, 2.0], [1.0, -1.0, 0.5]])
cov_factor = torch.tensor([[[0.2], [0.3], [0.4]], [[0.5], [0.1], [0.2]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 0.7, 0.6]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
expected = torch.stack([torch.distributions.MultivariateNormal(loc[i], covariance_matrix=cov_factor[i] @ cov_factor[i].T + torch.diag(cov_diag[i])).entropy() for i in range(2)])
assert dist.batch_shape == torch.Size([2])
assert dist.event_shape == torch.Size([3])
assert entropy.shape == torch.Size([2])
assert torch.isfinite(entropy).all()
assert torch.allclose(entropy, expected)
