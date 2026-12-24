import torch
input_tensor = torch.tensor([True, False, True, False], dtype=torch.bool)
expected = torch.tensor([False, True, False, True], dtype=torch.bool)
result = torch.bitwise_not(input_tensor)
assert torch.equal(result, expected)
assert result.dtype == torch.bool
assert result.shape == input_tensor.shape
out = torch.empty_like(input_tensor)
returned = torch.bitwise_not(input_tensor, out=out)
assert torch.equal(out, expected)
assert returned.data_ptr() == out.data_ptr()
scalar_input = torch.tensor(True, dtype=torch.bool)
scalar_result = torch.bitwise_not(scalar_input)
assert scalar_result.item() is False
empty_input = torch.empty((0,), dtype=torch.bool)
empty_result = torch.bitwise_not(empty_input)
assert empty_result.numel() == 0
assert empty_result.dtype == torch.bool
