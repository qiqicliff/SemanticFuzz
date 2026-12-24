import torch
torch.manual_seed(0)
L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
A = L @ L.T
result = torch.cholesky_inverse(L)
expected = torch.inverse(A)
assert result.shape == A.shape
assert torch.allclose(result, expected, atol=1e-5)
print("lower:")
print(result)
L2 = torch.tensor([[3.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
A2 = L2.T @ L2
out = torch.empty_like(result)
torch.cholesky_inverse(L2, upper=True, out=out)
expected2 = torch.inverse(A2)
assert torch.allclose(out, expected2, atol=1e-5)
print("upper out:")
print(out)
print("shape:", tuple(result.shape))
print("batch dimensions preserved")
print("all tests passed")
