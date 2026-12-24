import torch
torch.set_default_dtype(torch.float32)
values = torch.tensor([-3, -1, 3, 5], dtype=torch.int64)
divisor = torch.tensor(2, dtype=torch.int64)
result = torch.div(values, divisor)
assert result.dtype == torch.float32
assert torch.allclose(result, torch.tensor([-1.5, -0.5, 1.5, 2.5]))
floor_result = torch.div(values, divisor, rounding_mode="floor")
assert torch.equal(floor_result, torch.tensor([-2, -1, 1, 2]))
trunc_result = torch.div(values, divisor, rounding_mode="trunc")
assert torch.equal(trunc_result, torch.tensor([-1, 0, 1, 2]))
float_values = torch.tensor([-3.0, -1.0, 3.0, 5.0])
default_result = torch.div(float_values, 2)
assert default_result.dtype == torch.float32
assert torch.allclose(default_result, torch.tensor([-1.5, -0.5, 1.5, 2.5]))
out = torch.empty_like(default_result)
torch.div(float_values, 2, out=out)
assert torch.allclose(out, default_result)
assert torch.equal(out, default_result)
rounded_float = torch.div(float_values, 2, rounding_mode="floor")
assert torch.allclose(rounded_float, torch.tensor([-2.0, -1.0, 1.0, 2.0]))
assert rounded_float.dtype == torch.float32
print("torch.div scalar and out tests passed")
