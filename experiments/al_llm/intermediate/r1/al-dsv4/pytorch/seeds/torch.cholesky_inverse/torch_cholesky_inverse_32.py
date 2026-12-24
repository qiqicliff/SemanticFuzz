import torch

L = torch.tensor([[2.0, 0.0], [1.0, 2.0]], dtype=torch.float32)
A = L @ L.T
result = torch.cholesky_inverse(L)
expected = torch.inverse(A)
assert result.shape == expected.shape
assert result.dtype == expected.dtype
assert torch.allclose(result, expected)
I = result @ A
eye = torch.eye(2, dtype=torch.float32)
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
