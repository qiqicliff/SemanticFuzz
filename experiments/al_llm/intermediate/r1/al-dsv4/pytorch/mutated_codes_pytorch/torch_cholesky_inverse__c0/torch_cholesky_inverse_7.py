import torch

U = torch.tensor([[2.0 + 0.0j, 1.0 + 1.0j], [0.0 + 0.0j, 2.0 + 0.0j]], dtype=torch.complex128)
out = torch.empty(2, 2, dtype=torch.complex128)
result = torch.cholesky_inverse(U, upper=True, out=out)
expected = torch.tensor([[0.375 + 0.0j, -0.125 - 0.125j], [-0.125 + 0.125j, 0.25 + 0.0j]], dtype=torch.complex128)

assert result is out
assert torch.allclose(result, expected)
assert torch.allclose(result, result.conj().T)

print("U:")
print(U)
print("result:")
print(result)
print("expected:")
print(expected)
print("dtype:", result.dtype)
print("shape:", result.shape)

print("test passed")
