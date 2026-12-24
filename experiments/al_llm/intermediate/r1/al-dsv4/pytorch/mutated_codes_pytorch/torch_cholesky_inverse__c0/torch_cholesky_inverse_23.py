import torch

L = torch.tensor([[3.0, 1.0, 1.0],
                  [0.0, 2.0, 1.0],
                  [0.0, 0.0, 2.0]], dtype=torch.float32)
A = L.t() @ L
out = torch.empty(3, 3, dtype=torch.float32)
result = torch.cholesky_inverse(L, upper=True, out=out)
expected = torch.inverse(A)

print("L:")
print(L)
print("A:")
print(A)
print("result:")
print(result)
print("expected:")
print(expected)

assert result is out
assert torch.allclose(result, expected)
assert torch.allclose(result @ A, torch.eye(3, dtype=torch.float32), atol=1e-5)
