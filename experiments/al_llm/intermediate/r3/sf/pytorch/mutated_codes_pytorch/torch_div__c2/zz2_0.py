import torch
input_tensor = torch.tensor([[4.0, 6.0], [8.0, 12.0]], dtype=torch.float32)
other_tensor = torch.tensor([9223372036854775807, 9223372036854775807],
    dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert not torch.isnan(result).any()
assert not torch.isinf(result).any()
other_scalar = 2.0
result_scalar = torch.div(input_tensor, other_scalar)
assert result_scalar.shape == input_tensor.shape
assert result_scalar.dtype == torch.float32
out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=out_tensor)
assert out_tensor.shape == input_tensor.shape
assert out_tensor.dtype == torch.float32
result_floor = torch.div(input_tensor, other_tensor, rounding_mode='floor')
assert result_floor.shape == input_tensor.shape
assert result_floor.dtype == torch.float32
result_trunc = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result_trunc.shape == input_tensor.shape
assert result_trunc.dtype == torch.float32
