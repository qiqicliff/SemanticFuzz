import torch

U = torch.tensor([[2.0, 1.0], [0.0, 2.0]], dtype=torch.float32)
out = torch.empty_like(U)
result = torch.cholesky_inverse(U, upper=True, out=out)
print("result:")
print(result)
print("out is result:", result is out)

A = U.T @ U
print("A:")
print(A)
identity = A @ result
print("identity check:")
print(identity)

expected = torch.linalg.inv(A)
diff = (result - expected).abs().max().item()
print("max abs diff:", diff)
assert diff < 1e-5
print("program 2 done")
