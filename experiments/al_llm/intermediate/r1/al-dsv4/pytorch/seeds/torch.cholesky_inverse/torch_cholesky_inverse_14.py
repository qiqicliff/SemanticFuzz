import torch

L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j], [1.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)

result = torch.cholesky_inverse(L)

print("complex lower")
print(result)

A = L @ L.conj().T

identity = torch.eye(2, dtype=torch.complex64)

check = result @ A

print(check)

assert torch.allclose(check, identity, atol=1e-5)

print("ok")
print("done")
