import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
result = torch.cholesky_inverse(L)
print("result:")
print(result)

A = L @ L.T
print("A:")
print(A)
identity = result @ A
print("identity check:")
print(identity)
print("identity shape:", identity.shape)

expected = torch.linalg.inv(A)
diff = (result - expected).abs().max().item()
print("max abs diff:", diff)
assert diff < 1e-5

print("program 1 done")
