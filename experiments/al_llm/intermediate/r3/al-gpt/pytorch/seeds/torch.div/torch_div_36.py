import torch
torch.set_default_dtype(torch.float32)
input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
assert result.dtype == torch.float32
assert result.shape == input_tensor.shape
assert torch.allclose(result, torch.tensor([2.0, 2.0, 2.0]))
integer_input = torch.tensor([5, 8, 9], dtype=torch.int64)
integer_other = torch.tensor([2, 3, 4], dtype=torch.int64)
promoted = torch.div(integer_input, integer_other)
assert promoted.dtype == torch.float32
assert torch.allclose(promoted, torch.tensor([2.5, 8.0 / 3.0, 2.25]))
floor_result = torch.div(integer_input, integer_other, rounding_mode="floor")
assert torch.equal(floor_result, torch.tensor([2, 2, 2]))
trunc_result = torch.div(integer_input, integer_other, rounding_mode="trunc")
assert torch.equal(trunc_result, torch.tensor([2, 2, 2]))
out = torch.empty_like(result)
returned = torch.div(input_tensor, other_tensor, out=out)
assert returned is out
assert torch.allclose(out, result)
assert torch.equal(out, result)
print("torch.div basic tests passed")
