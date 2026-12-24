import torch
input_data = torch.tensor([[1.0, 3.0, 5.0],
                           [7.0, 9.0, 11.0]])
dim = -1
correction = 1
keepdim = False
result = torch.var(
    input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim
)
expected = torch.tensor([4.0, 4.0])
assert result.shape == (2,)
assert torch.allclose(result, expected)
assert result.ndim == input_data.ndim - 1
assert torch.isfinite(result).all()
print(result)
print("dim:", dim)
print("shape:", result.shape)
print("values finite:", torch.isfinite(result).all().item())
print("keepdim:", keepdim)
