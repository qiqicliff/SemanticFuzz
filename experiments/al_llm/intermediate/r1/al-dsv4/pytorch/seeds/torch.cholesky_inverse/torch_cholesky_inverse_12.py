import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)

result = torch.cholesky_inverse(L)

print("result:")
print(result)

identity = torch.eye(2, dtype=torch.float32)

reconstructed = L @ L.T

check = result @ reconstructed

print("check:")
print(check)

assert torch.allclose(check, identity, atol=1e-5)

print("ok")
