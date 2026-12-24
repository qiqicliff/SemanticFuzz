import torch
from torch.distributions import LowRankMultivariateNormal
loc = torch.arange(5, dtype=torch.float32)
cov_factor = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
cov_diag = torch.full((5,), 0.5)
dist = LowRankMultivariateNormal(loc, cov_factor, cov_diag)
value = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
log_prob = dist.log_prob(value)
cov_matrix = dist.covariance_matrix
print("log_prob:", log_prob.item())
print("covariance_matrix:", cov_matrix)
print("rank:", torch.linalg.matrix_rank(cov_matrix).item())
print("shape:", cov_matrix.shape)
