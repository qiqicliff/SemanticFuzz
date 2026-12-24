import torch

U = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(U, upper=True)
A = torch.matmul(U.transpose(-2, -1), U)
expected = torch.inverse(A)
lower = torch.cholesky_inverse(torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32))

assert result.shape == expected.shape
assert torch.allclose(result, expected)
assert torch.allclose(result, lower)

print("U:")
print(U)
print("A = U^T U:")
print(A)
print("inverse:")
print(result)
print("expected:")
print(expected)
print("lower result:")
print(lower)
print("upper matches lower:", torch.allclose(result, lower))
print("test_passed")
