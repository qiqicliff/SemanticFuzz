import torch

torch.manual_seed(0)
X = torch.randn(3, 3, dtype=torch.float32)
A = X @ X.T + torch.eye(3, dtype=torch.float32)
L = torch.linalg.cholesky(A)
result = torch.cholesky_inverse(L, upper=False)
print("result:")
print(result)

print("A:")
print(A)
identity = result @ A
print("identity check:")
print(identity)

expected = torch.linalg.inv(A)
diff = (result - expected).abs().max().item()
print("max abs diff:", diff)
assert diff < 1e-5
print("program 3 done")
