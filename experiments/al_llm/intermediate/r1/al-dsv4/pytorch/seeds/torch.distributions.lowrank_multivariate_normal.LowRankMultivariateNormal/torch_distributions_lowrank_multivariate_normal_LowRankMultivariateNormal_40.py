import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
cov_factor = torch.tensor([[[0.5, 0.1], [0.2, 0.4], [0.3, 0.6]], [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]])
cov_diag = torch.tensor([[0.8, 0.9, 1.0], [1.1, 1.2, 1.3]])
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
entropy = dist.entropy()
assert entropy.shape == torch.Size([2])
assert torch.all(entropy > 0)
print("batch entropy:", entropy)
print("first:", entropy[0].item())
print("second:", entropy[1].item())
print("done")
