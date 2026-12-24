import torch

L = torch.tensor([[[2.0, 0.0], [1.0, 2.0]], [[3.0, 0.0], [2.0, 3.0]]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
A = torch.matmul(L, L.transpose(-2, -1))
expected = torch.inverse(A)

assert result.shape == expected.shape
assert result.shape == (2, 2, 2)
assert torch.allclose(result, expected)

print("batch L:")
print(L)
print("batch A:")
print(A)
print("batch inverse:")
print(result)
print("expected:")
print(expected)
print("result shape:", result.shape)
print("allclose:", torch.allclose(result, expected))
print("test_passed")
