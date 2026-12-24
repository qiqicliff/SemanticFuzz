import torch

torch.manual_seed(1)
Xr = torch.randn(3, 3, dtype=torch.float32)
Xi = torch.randn(3, 3, dtype=torch.float32)
X = torch.complex(Xr, Xi)
A = X @ X.conj().T + torch.eye(3, dtype=torch.complex64)
L = torch.linalg.cholesky(A)
result = torch.cholesky_inverse(L)
print("result:")
print(result)

identity = result @ A
print("identity check:")
print(identity)

expected = torch.linalg.inv(A)
diff = (result - expected).abs().max().item()
print("max abs diff:", diff)
assert diff < 1e-5
print("program 4 done")
