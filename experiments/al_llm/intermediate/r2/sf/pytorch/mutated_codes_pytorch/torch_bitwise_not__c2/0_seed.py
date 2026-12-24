import torch

# Test with integral types
input_int32 = torch.tensor([1, -2, 3, 0], dtype=torch.int32)
result_int32 = torch.bitwise_not(input_int32)
assert result_int32.dtype == torch.int32
assert result_int32.shape == input_int32.shape

input_int64 = torch.tensor([1, -2, 3, 0], dtype=torch.int64)
result_int64 = torch.bitwise_not(input_int64)
assert result_int64.dtype == torch.int64
assert result_int64.shape == input_int64.shape

# Test with boolean type
input_bool = torch.tensor([True, False, True], dtype=torch.bool)
result_bool = torch.bitwise_not(input_bool)
assert result_bool.dtype == torch.bool
assert result_bool.shape == input_bool.shape

# Test out parameter
out_tensor = torch.empty_like(input_int32)
torch.bitwise_not(input_int32, out=out_tensor)
assert out_tensor.dtype == torch.int32
assert out_tensor.shape == input_int32.shape

# Test error for float type
try:
    torch.bitwise_not(torch.tensor([1.0, 2.0], dtype=torch.float32))
    assert False, "Expected TypeError for float input"
except TypeError:
    pass