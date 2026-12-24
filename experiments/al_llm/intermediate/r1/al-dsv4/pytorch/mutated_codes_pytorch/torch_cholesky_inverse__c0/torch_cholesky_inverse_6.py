import torch

L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j], [1.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)
result = torch.cholesky_inverse(L)
expected = torch.tensor([[0.375 + 0.0j, -0.125 + 0.125j], [-0.125 - 0.125j, 0.25 + 0.0j]], dtype=torch.complex64)

assert result.shape == (2, 2)
assert torch.allclose(result, expected)
assert torch.allclose(result, result.conj().T)

print("L:")
print(L)
print("result:")
print(result)
print("expected:")
print(expected)
print("dtype:", result.dtype)
print("shape:", result.shape)

assert result.is_complex()
print("test passed")
