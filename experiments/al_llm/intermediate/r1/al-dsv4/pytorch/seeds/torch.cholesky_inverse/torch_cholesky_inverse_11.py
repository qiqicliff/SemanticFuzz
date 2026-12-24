import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
out = torch.empty(2, 2, dtype=torch.float32)
result = torch.cholesky_inverse(L, out=out)
expected = torch.tensor([[0.3125, -0.125], [-0.125, 0.25]], dtype=torch.float32)

assert result.shape == expected.shape
assert torch.allclose(result, expected)
assert torch.allclose(out, expected)

print("L:")
print(L)
print("out:")
print(out)
print("result:")
print(result)
print("expected:")
print(expected)
print("result is out:", result is out)
print("out values:")
print(out)
print("test_passed")
