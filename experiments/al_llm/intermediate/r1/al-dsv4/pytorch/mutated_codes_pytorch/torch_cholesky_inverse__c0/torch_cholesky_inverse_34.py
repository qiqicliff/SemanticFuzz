import torch

L = torch.tensor([[2.0 + 0.0j, 0.0 + 0.0j],
                  [1.0 + 1.0j, 2.0 + 0.0j]], dtype=torch.complex64)
A = L @ L.conj().T
result = torch.cholesky_inverse(L)
expected = torch.inverse(A)
assert torch.allclose(result, expected)
I = result @ A
eye = torch.eye(2, dtype=torch.complex64)
assert torch.allclose(I, eye)
print("L:", L)
print("A:", A)
print("inverse:", result)
print("expected:", expected)
print("identity:", I)
print("allclose inverse:", torch.allclose(result, expected))
print("allclose identity:", torch.allclose(I, eye))
print("dtype:", result.dtype)
print("shape:", result.shape)
print("mode: lower complex")
