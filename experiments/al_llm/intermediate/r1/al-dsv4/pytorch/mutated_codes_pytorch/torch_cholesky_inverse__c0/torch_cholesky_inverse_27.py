import torch

U = torch.tensor([[2.0 + 0.0j, 1.0 - 1.0j], [0.0 + 0.0j, 2.0 + 0.0j]], dtype=torch.cdouble)
A = U.conj().T @ U
out = torch.empty_like(U)

result = torch.cholesky_inverse(U, upper=True, out=out)

print("U:")
print(U)
print("A = U^H U:")
print(A)
print("Inverse:")
print(result)

expected = torch.inverse(A)
print("Matches torch.inverse:")
print(torch.allclose(result, expected))

assert result is out
assert torch.allclose(result, expected)
