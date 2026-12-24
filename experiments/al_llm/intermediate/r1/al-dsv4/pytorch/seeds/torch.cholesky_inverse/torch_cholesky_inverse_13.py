import torch

L = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)

result = torch.cholesky_inverse(L, upper=True)

print("upper=True")
print(result)

A = L.T @ L

identity = torch.eye(2, dtype=torch.float32)

check = result @ A

print(check)

assert torch.allclose(check, identity, atol=1e-5)

print("ok")
print("done")
