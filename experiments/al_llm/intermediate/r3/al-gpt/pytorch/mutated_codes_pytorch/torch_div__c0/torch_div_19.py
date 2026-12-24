import torch
input_tensor = torch.tensor([[12, 18], [20, 25]], dtype=torch.int32)
other_tensor = torch.tensor([2, 5, 4], dtype=torch.int64)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([[6.0, 3.6, 3.0], [10.0, 5.0, 5.0]])
assert result.shape == (2, 3)
assert result.dtype == torch.get_default_dtype()
assert torch.equal(result, expected)
assert torch.is_floating_point(result)
assert result[0, 0].item() == 6.0
assert result[0, 1].item() == 3.6
assert result[0, 2].item() == 3.0
assert result[1, 0].item() == 10.0
assert result[1, 1].item() == 5.0
assert result[1, 2].item() == 5.0
assert torch.allclose(result.sum(dim=1), torch.tensor([12.6, 20.0]))
assert torch.equal(input_tensor, torch.tensor([[12, 18], [20, 25]], dtype=torch.int32))
assert torch.equal(other_tensor, torch.tensor([2, 5, 4], dtype=torch.int64))
print(result)
