import torch

U = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float64)
A = U.T @ U

result = torch.cholesky_inverse(U, upper=True)

print("U:")
print(U)
print("A = U^T U:")
print(A)
print("Inverse via cholesky_inverse:")
print(result)

expected = torch.inverse(A)
print("Matches torch.inverse:")
print(torch.allclose(result, expected))

assert result.dtype == torch.float64
assert result.shape == (2, 2)
assert torch.allclose(result, expected)
