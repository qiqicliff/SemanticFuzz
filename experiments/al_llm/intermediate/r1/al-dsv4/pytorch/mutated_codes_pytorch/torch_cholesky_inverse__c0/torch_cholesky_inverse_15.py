import torch

L = torch.tensor([[3.0, 0.0], [2.0, 1.0]], dtype=torch.float64)
out = torch.empty(2, 2, dtype=torch.float64)

result = torch.cholesky_inverse(L, upper=False, out=out)

print("out parameter")
print(result)
print(out)

A = L @ L.T

identity = torch.eye(2, dtype=torch.float64)

check = out @ A

print(check)

assert torch.allclose(check, identity, atol=1e-8)

print("ok")
