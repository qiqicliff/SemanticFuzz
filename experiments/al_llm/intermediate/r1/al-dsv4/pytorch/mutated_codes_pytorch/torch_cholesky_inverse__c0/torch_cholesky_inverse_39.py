import torch

L1 = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
L2 = torch.tensor([[1.0, 0.0], [0.5, 1.5]], dtype=torch.float32)
L = torch.stack([L1, L2])
A = L @ L.transpose(-2, -1)
result = torch.cholesky_inverse(L)
expected = torch.linalg.inv(A)
print("L:")
print(L)
print("A:")
print(A)
print("result:")
print(result)
print("expected:")
print(expected)
assert result.shape == (2, 2, 2)
assert result.dtype == torch.float32
assert result.device == L.device
assert torch.allclose(result, expected, atol=1e-5)
print("batch test passed")
