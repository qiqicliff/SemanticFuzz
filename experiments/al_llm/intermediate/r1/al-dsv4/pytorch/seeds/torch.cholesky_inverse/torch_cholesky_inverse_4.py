import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
expected = torch.tensor([[0.3125, -0.125], [-0.125, 0.25]], dtype=torch.float32)

assert result.shape == (2, 2)
assert torch.allclose(result, expected)
assert torch.equal(result, result.T)

print("L:")
print(L)
print("result:")
print(result)
print("expected:")
print(expected)
print("dtype:", result.dtype)

assert result.dtype == torch.float32

print("test passed")
