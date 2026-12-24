import torch

U = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float64)
out = torch.empty(2, 2, dtype=torch.float64)
result = torch.cholesky_inverse(U, upper=True, out=out)
expected = torch.tensor([[0.3125, -0.125], [-0.125, 0.25]], dtype=torch.float64)

assert result is out
assert torch.allclose(result, expected)
assert result.dtype == torch.float64

print("U:")
print(U)
print("result:")
print(result)
print("expected:")
print(expected)
print("dtype:", result.dtype)
print("shape:", result.shape)

print("test passed")
