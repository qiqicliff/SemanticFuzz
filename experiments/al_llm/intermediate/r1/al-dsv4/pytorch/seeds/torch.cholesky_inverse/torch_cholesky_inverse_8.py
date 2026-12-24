import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
expected = torch.tensor([[0.3125, -0.125], [-0.125, 0.25]], dtype=torch.float32)

assert result.shape == expected.shape
assert result.dtype == expected.dtype
assert torch.allclose(result, expected)

print("L:")
print(L)
print("result:")
print(result)
print("expected:")
print(expected)
print("result shape:", result.shape)
print("result dtype:", result.dtype)
print("allclose:", torch.allclose(result, expected))
print("test_passed")
print("done")
