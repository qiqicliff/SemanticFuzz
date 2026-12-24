import torch

L = torch.tensor([[3.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.0, 1.0, 1.0]], dtype=torch.float32)
U = L.T
result = torch.cholesky_inverse(U, upper=True)
A = U.T @ U
expected = torch.inverse(A)
assert torch.allclose(result, expected)
I = result @ A
eye = torch.eye(3, dtype=torch.float32)
assert torch.allclose(I, eye)
print("U:", U)
print("A:", A)
print("inverse:", result)
print("expected:", expected)
print("identity:", I)
print("allclose inverse:", torch.allclose(result, expected))
print("allclose identity:", torch.allclose(I, eye))
print("dtype:", result.dtype)
print("shape:", result.shape)
print("upper:", True)
