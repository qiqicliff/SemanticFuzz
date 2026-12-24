import torch
input_int = torch.tensor([9223372036854775807, 9223372036854775807, 
    9223372036854775807], dtype=torch.int32)
other_int = torch.tensor([2, 3, 4], dtype=torch.int32)
result_int = torch.div(input_int, other_int)
assert result_int.dtype == torch.float32
assert result_int.shape == torch.Size([3])
input_float = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_float = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result_float = torch.div(input_float, other_float)
assert result_float.dtype == torch.float32
assert result_float.shape == torch.Size([3])
result_floor = torch.div(input_float, other_float, rounding_mode='floor')
assert result_floor.dtype == torch.float32
assert result_floor.shape == torch.Size([3])
result_trunc = torch.div(input_float, other_float, rounding_mode='trunc')
assert result_trunc.dtype == torch.float32
assert result_trunc.shape == torch.Size([3])
out_tensor = torch.empty(3, dtype=torch.float32)
torch.div(input_float, other_float, out=out_tensor)
assert out_tensor.dtype == torch.float32
assert out_tensor.shape == torch.Size([3])
result_scalar = torch.div(input_float, 2.0)
assert result_scalar.dtype == torch.float32
assert result_scalar.shape == torch.Size([3])
