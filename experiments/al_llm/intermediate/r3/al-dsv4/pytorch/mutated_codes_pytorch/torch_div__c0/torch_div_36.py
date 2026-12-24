import torch

input_tensor = torch.tensor([7, -7, 8], dtype=torch.int64)
other_tensor = torch.tensor([2, 2, 3], dtype=torch.int64)
result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
print("floor result:", result)
print("dtype:", result.dtype)
expected = torch.tensor([3, -4, 2], dtype=torch.int64)
assert torch.equal(result, expected)
assert result.dtype == torch.int64

float_input = torch.tensor([7.0, -7.0, 8.0])
float_other = torch.tensor([2.0, 2.0, 3.0])
float_result = torch.div(float_input, float_other, rounding_mode="floor")
print("float floor result:", float_result)
expected_float = torch.tensor([3.0, -4.0, 2.0])
assert torch.equal(float_result, expected_float)

trunc_result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")
print("trunc result:", trunc_result)
expected_trunc = torch.tensor([3, -3, 2], dtype=torch.int64)
assert torch.equal(trunc_result, expected_trunc)
print("ok")
