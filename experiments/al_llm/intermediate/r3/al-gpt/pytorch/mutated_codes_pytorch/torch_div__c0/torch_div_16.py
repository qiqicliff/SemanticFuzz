import torch
torch.set_default_dtype(torch.float64)
input_tensor = torch.tensor([8, 9, 10], dtype=torch.int32)
other_tensor = torch.tensor([2, 3, 4], dtype=torch.int64)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([4.0, 3.0, 2.5])
assert result.dtype == torch.get_default_dtype()
assert torch.equal(result, expected)
assert result.shape == input_tensor.shape
assert result.device == input_tensor.device
assert torch.is_floating_point(result)
assert result[0].item() == 4.0
assert result[1].item() == 3.0
assert result[2].item() == 2.5
negative_input = torch.tensor([-8, -9, 10], dtype=torch.int32)
negative_other = torch.tensor([2, 3, -4], dtype=torch.int64)
negative_result = torch.div(negative_input, negative_other)
assert negative_result.dtype == torch.get_default_dtype()
assert torch.equal(negative_result, torch.tensor([-4.0, -3.0, -2.5]))
assert torch.allclose(result.abs(), negative_result.abs())
print(result)
