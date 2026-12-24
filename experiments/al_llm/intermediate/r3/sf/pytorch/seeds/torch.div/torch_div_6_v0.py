import torch

input_tensor = torch.tensor([5.0, -7.0, 8.0, -10.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0, 3.0], dtype=torch.float32)

result = torch.div(input_tensor, other_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32

result_floor = torch.div(input_tensor, other_tensor, rounding_mode="floor")
assert result_floor.shape == input_tensor.shape
assert result_floor.dtype == torch.float32
assert torch.all(result_floor <= result)  # floor division should not exceed exact division

result_out = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=result_out)
assert result_out.shape == input_tensor.shape
assert result_out.dtype == torch.float32
assert torch.allclose(result_out, result, atol=1e-6)

try:
    torch.div(input_tensor, other_tensor, rounding_mode="invalid")
    assert False, "Expected ValueError for invalid rounding_mode"
except ValueError:
    pass