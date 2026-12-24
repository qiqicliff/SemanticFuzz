import torch

input_tensor = torch.tensor([9, -9, 10], dtype=torch.int32)
other_tensor = torch.tensor([4, 4, 3], dtype=torch.int32)
out_tensor = torch.empty(3, dtype=torch.int64)
result = torch.div(input_tensor, other_tensor, rounding_mode="trunc", out=out_tensor)
print("trunc out result:", result)
print("out_tensor:", out_tensor)
assert result is out_tensor
expected = torch.tensor([2, -2, 3], dtype=torch.int64)
assert torch.equal(out_tensor, expected)
print("dtype:", out_tensor.dtype)
assert out_tensor.dtype == torch.int64

float_input = torch.tensor([9.0, -9.0, 10.0])
float_other = torch.tensor([4.0, 4.0, 3.0])
float_out = torch.empty(3, dtype=torch.float32)
float_result = torch.div(float_input, float_other, rounding_mode="trunc", out=float_out)
print("float trunc out:", float_result)
expected_float = torch.tensor([2.0, -2.0, 3.0])
assert torch.equal(float_out, expected_float)

print("ok")
