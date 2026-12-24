import torch

# Test with int32 tensor
input_int = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result_int = torch.bitwise_not(input_int)
assert result_int.dtype == torch.int32
assert result_int.shape == input_int.shape

# Test with bool tensor (logical NOT)
input_bool = torch.tensor([True, False, True, False], dtype=torch.bool)
result_bool = torch.bitwise_not(input_bool)
assert result_bool.dtype == torch.bool
assert result_bool.shape == input_bool.shape

# Test with out parameter
output_tensor = torch.empty_like(input_int)
torch.bitwise_not(input_int, out=output_tensor)
assert output_tensor.dtype == torch.int32
assert output_tensor.shape == input_int.shape

# Test with different integer dtype
input_int8 = torch.tensor([1, -2, 3, 0], dtype=torch.int8)
result_int8 = torch.bitwise_not(input_int8)
assert result_int8.dtype == torch.int8
assert result_int8.shape == input_int8.shape