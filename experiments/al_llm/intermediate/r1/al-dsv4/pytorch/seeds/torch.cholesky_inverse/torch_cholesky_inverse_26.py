import torch

L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j], [1.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.cfloat)
A = L @ L.conj().T

result = torch.cholesky_inverse(L)

print("L:")
print(L)
print("A:")
print(A)
print("Inverse:")
print(result)

expected = torch.inverse(A)
print("Matches torch.inverse:")
print(torch.allclose(result, expected))

assert result.dtype == torch.cfloat
assert result.shape == (2, 2)
assert torch.allclose(result, expected)
