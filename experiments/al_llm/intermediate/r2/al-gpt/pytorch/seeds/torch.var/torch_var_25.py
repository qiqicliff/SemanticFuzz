import torch
input_data = torch.tensor([[1.0, 2.0, 3.0],
                           [4.0, 5.0, 6.0]])
dim = 1
correction = 0
keepdim = True
result = torch.var(
    input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim
)
expected = torch.tensor([[2.0 / 3.0],
                         [2.0 / 3.0]])
assert result.shape == (2, 1)
assert torch.allclose(result, expected)
assert result.ndim == input_data.ndim
print(result)
print("shape:", result.shape)
print("correction:", correction)
print("keepdim:", keepdim)
