import torch

L = torch.tensor([[3.0, 0.0, 0.0], [1.0, 2.0, 0.0], [0.5, -1.0, 2.0]], dtype=torch.float64)
U = L.T
A = U.T @ U
result = torch.cholesky_inverse(U, upper=True)
expected = torch.linalg.inv(A)
print("U:")
print(U)
print("A:")
print(A)
print("result:")
print(result)
print("expected:")
print(expected)
print("dtype:", result.dtype)
print("shape:", result.shape)
assert result.shape == (3, 3)
assert result.dtype == torch.float64
assert torch.allclose(result, expected, atol=1e-8)
print("upper test passed")
