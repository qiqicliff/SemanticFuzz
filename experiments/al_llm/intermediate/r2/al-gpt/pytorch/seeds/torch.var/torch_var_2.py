import torch
input_data = torch.tensor([[[1.0, 2.0], [3.0, 4.0]],
                           [[5.0, 6.0], [7.0, 8.0]]])
result = torch.var(input_data, dim=(0, 2), correction=1, keepdim=True)
expected = torch.tensor([[[5.0], [5.0]]])
print(result)
print(result.shape)
assert torch.allclose(result, expected)
assert result.shape == (1, 2, 1)
out_tensor = torch.empty((1, 2, 1))
returned = torch.var(input_data, dim=(0, 2), correction=1,
                     keepdim=True, out=out_tensor)
assert returned is out_tensor
assert torch.allclose(out_tensor, expected)
print(out_tensor)
all_variance = torch.var(input_data, correction=1)
print(all_variance)
assert torch.isclose(all_variance, torch.tensor(6.0))
assert input_data.numel() == 8
print("program 3 passed")
