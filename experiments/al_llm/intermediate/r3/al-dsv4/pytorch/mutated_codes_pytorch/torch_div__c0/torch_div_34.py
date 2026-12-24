import torch

input_tensor = torch.tensor([4, 6, 8], dtype=torch.int32)
other_tensor = torch.tensor([2, 3, 4], dtype=torch.int32)
result = torch.div(input_tensor, other_tensor)

print("result:", result)
print("dtype:", result.dtype)

default_dtype = torch.get_default_dtype()
print("default:", default_dtype)
expected = torch.tensor([2.0, 2.0, 2.0], dtype=default_dtype)
assert torch.equal(result, expected)
assert result.dtype == default_dtype

float_input = torch.tensor([4.0, 6.0, 8.0])
float_other = torch.tensor([2.0, 3.0, 4.0])
float_result = torch.div(float_input, float_other)
print("float_result:", float_result)
assert torch.equal(float_result, torch.tensor([2.0, 2.0, 2.0]))
assert float_result.dtype == torch.float32

print("ok")
