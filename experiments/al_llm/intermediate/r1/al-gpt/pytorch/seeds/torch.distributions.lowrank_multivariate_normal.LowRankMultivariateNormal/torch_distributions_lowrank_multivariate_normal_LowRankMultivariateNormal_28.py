import torch
from torch.distributions import LowRankMultivariateNormal
torch.manual_seed(7)
loc = torch.zeros((2, 3), dtype=torch.float64)
cov_factor = torch.tensor([[[0.4], [0.1], [0.2]], [[0.2], [0.3], [0.5]]], dtype=torch.float64)
cov_diag = torch.tensor([[0.7, 0.8, 0.9], [1.0, 1.1, 1.2]], dtype=torch.float64)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.ones((2, 3), dtype=torch.float64)
print("batch_shape:", dist.batch_shape)
print("covariance:", dist.covariance_matrix)
print("variance:", dist.variance)
print("log_prob:", dist.log_prob(value))
print("sample_shape:", dist.sample((4,)).shape)
