import torch

L = torch.tensor([[3.0 + 0.0j, 0.0 + 0.0j],
                  [1.0 + 2.0j, 2.0 + 0.0j]], dtype=torch.complex64)
U = L.conj().T
A = U.conj().T @ U
out = torch.empty(2, 2, dtype=torch.complex64)
result = torch.cholesky_inverse(U, upper=True, out=out)
expected = torch.inverse(A)
assert result is out
assert torch.allclose(result, expected)
I = result @ A
eye = torch.eye(2, dtype=torch.complex64)
assert torch.allclose(I, eye)
print("U:", U)
print("A:", A)
print("inverse:", result)
print("allclose inverse:", torch.allclose(result, expected))
print("allclose identity:", torch.allclose(I, eye))
print("dtype:", result.dtype)
print("shape:", result.shape)
