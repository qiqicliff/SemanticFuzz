import torch
input_tensor = torch.tensor([10, -7, 15, -12], dtype=torch.int32)
other_tensor = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807, 9223372036854775807], dtype=torch.int32)
result = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result.dtype == torch.int32
assert result.shape == input_tensor.shape
assert torch.all(result == torch.tensor([3, -3, -3, -2], dtype=torch.int32))
input_float = torch.tensor([10.5, -7.2, 15.8, -12.1], dtype=torch.float32)
other_float = torch.tensor([3.0, 2.0, -4.0, 5.0], dtype=torch.float32)
result_float = torch.div(input_float, other_float, rounding_mode='trunc')
assert result_float.dtype == torch.float32
assert result_float.shape == input_float.shape
assert torch.all(result_float == torch.tensor([3.0, -3.0, -3.0, -2.0],
    dtype=torch.float32))
