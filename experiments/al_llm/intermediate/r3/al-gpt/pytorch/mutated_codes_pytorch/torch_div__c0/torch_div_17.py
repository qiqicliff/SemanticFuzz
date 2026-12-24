import torch
input_tensor = torch.tensor([7.5, -9.0, 2.0], dtype=torch.float32)
other_tensor = torch.tensor([2, 4, 8], dtype=torch.int64)
out_tensor = torch.empty(3, dtype=torch.float32)
result = torch.div(input_tensor, other_tensor, out=out_tensor)
expected = torch.tensor([3.75, -2.25, 0.25], dtype=torch.float32)
assert result is out_tensor
assert result.dtype == torch.float32
assert result.shape == input_tensor.shape
assert torch.allclose(result, expected)
assert torch.equal(input_tensor, torch.tensor([7.5, -9.0, 2.0]))
assert torch.equal(other_tensor, torch.tensor([2, 4, 8]))
assert result[0].item() == 3.75
assert result[1].item() == -2.25
assert result[2].item() == 0.25
assert torch.isfinite(result).all()
assert not torch.equal(result, input_tensor)
assert result.device == input_tensor.device
assert out_tensor.data_ptr() == result.data_ptr()
print(result)
