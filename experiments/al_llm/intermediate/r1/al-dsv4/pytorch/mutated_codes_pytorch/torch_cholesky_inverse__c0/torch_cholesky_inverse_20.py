import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
A = L @ L.t()
result = torch.cholesky_inverse(L, upper=False)
expected = torch.inverse(A)

print("L:")
print(L)
print("A:")
print(A)
print("result:")
print(result)
print("expected:")
print(expected)

print("product:")
print(result @ A)

assert result.shape == expected.shape
assert torch.allclose(result, expected)
assert torch.allclose(result @ A, torch.eye(2, dtype=torch.float32), atol=1e-5)
