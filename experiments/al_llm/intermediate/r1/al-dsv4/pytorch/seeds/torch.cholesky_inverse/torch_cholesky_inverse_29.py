import torch
torch.manual_seed(1)
batch = 3
n = 4
M = torch.randn(batch, n, n)
A = M @ M.transpose(-1, -2) + batch * torch.eye(n)
L = torch.linalg.cholesky(A)
result = torch.cholesky_inverse(L)
expected = torch.inverse(A)
assert result.shape == A.shape
assert torch.allclose(result, expected, atol=1e-4)
print("batch lower inverse:")
print(result)
U = L.transpose(-1, -2).contiguous()
result_upper = torch.cholesky_inverse(U, upper=True)
assert torch.allclose(result_upper, expected, atol=1e-4)
print("batch upper inverse:")
print(result_upper)
print("batch size:", batch)
print("matrix size:", n)
print("done")
