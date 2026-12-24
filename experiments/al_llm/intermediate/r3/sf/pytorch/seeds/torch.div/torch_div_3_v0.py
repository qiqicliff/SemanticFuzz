import torch

# 浮点数除法
input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
assert result.shape == input_tensor.shape
assert result.dtype == torch.float32

# 整数除法，无 rounding_mode
input_int = torch.tensor([5, 9, 12], dtype=torch.int32)
other_int = torch.tensor([2, 3, 4], dtype=torch.int32)
result_int = torch.div(input_int, other_int)
assert result_int.shape == input_int.shape
assert result_int.dtype == torch.int32

# 类型提升：float 除以 int
input_float = torch.tensor([5.0, 9.0, 12.0], dtype=torch.float64)
other_int2 = torch.tensor([2, 3, 4], dtype=torch.int16)
result_promote = torch.div(input_float, other_int2)
assert result_promote.dtype == torch.float64

# 使用 rounding_mode='floor'
result_floor = torch.div(input_tensor, other_tensor, rounding_mode='floor')
assert result_floor.shape == input_tensor.shape
assert result_floor.dtype == torch.float32

# 使用 rounding_mode='trunc'
result_trunc = torch.div(input_tensor, other_tensor, rounding_mode='trunc')
assert result_trunc.shape == input_tensor.shape
assert result_trunc.dtype == torch.float32

# out 参数
out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=out_tensor)
assert out_tensor.shape == input_tensor.shape
assert out_tensor.dtype == torch.float32

# 复数除法
input_complex = torch.tensor([3+4j, 5+12j], dtype=torch.complex64)
other_complex = torch.tensor([1+1j, 1+2j], dtype=torch.complex64)
result_complex = torch.div(input_complex, other_complex)
assert result_complex.shape == input_complex.shape
assert result_complex.dtype == torch.complex64