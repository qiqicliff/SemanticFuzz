import torch

L = torch.tensor([[2.0+0.0j, 0.0+0.0j], [1.0+1.0j, 2.0+0.0j]], dtype=torch.complex64)
A = L @ L.conj().T
result = torch.cholesky_inverse(L)
expected = torch.inverse(A)

print("L:")
print(L)
print("A:")
print(A)
print("result:")
print(result)
print("expected:")
print(expected)
print("shape:", result.shape)
print("residual:")
print(result @ A)

assert torch.allclose(result, expected)
assert torch.allclose(result @ A, torch.eye(2, dtype=torch.complex64), atol=1e-5)
