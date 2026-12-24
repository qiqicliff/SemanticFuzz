import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
A = L @ L.T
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
assert result.shape == (2, 2)
assert result.dtype == torch.float32
det = torch.det(A)
print("det:")
print(det)
assert torch.allclose(result, expected, atol=1e-5)
print("test passed")
