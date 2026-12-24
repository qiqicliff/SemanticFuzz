import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
upper = False
out = torch.empty_like(L)

result = torch.cholesky_inverse(L, upper=upper, out=out)

print("L:")
print(L)
print("Inverse:")
print(result)
print("Same as out:")
print(result is out)

expected = torch.inverse(L @ L.T)
print("Matches explicit inverse:")
print(torch.allclose(result, expected))

assert result.shape == L.shape
assert result.dtype == L.dtype
