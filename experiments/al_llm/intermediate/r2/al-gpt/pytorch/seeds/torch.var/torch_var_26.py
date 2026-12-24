import torch
input_data = torch.tensor([[2.0, 4.0],
                           [6.0, 8.0],
                           [10.0, 12.0]])
output = torch.empty(2)
dim = 0
correction = 0
keepdim = False
result = torch.var(
    input_data,
    dim=dim,
    correction=correction,
    keepdim=keepdim,
    out=output
)
expected = torch.tensor([32.0 / 3.0, 32.0 / 3.0])
assert result is output
assert result.shape == (2,)
assert torch.allclose(result, expected)
print(result)
print("output storage reused:", result.data_ptr() == output.data_ptr())
print("shape:", result.shape)
print("correction:", correction)
