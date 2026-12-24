import torch
torch.set_default_dtype(torch.float32)
input_tensor = torch.tensor([[5], [-5]], dtype=torch.int64)
other_tensor = torch.tensor([[2, 3, 4]], dtype=torch.int64)
quotient = torch.div(input_tensor, other_tensor)
assert quotient.dtype == torch.float32
expected = torch.tensor([[2.5, 5.0 / 3.0, 1.25], [-2.5, -5.0 / 3.0, -1.25]])
assert torch.allclose(quotient, expected)
assert quotient.shape == (2, 3)
floor_result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
assert torch.equal(floor_result, torch.tensor([[2, 1, 1], [-3, -2, -2]]))
trunc_result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")
assert torch.equal(trunc_result, torch.tensor([[2, 1, 1], [-2, -1, -1]]))
float_other = torch.tensor([[2.0, 4.0, 5.0]])
float_result = torch.div(input_tensor, float_other)
assert float_result.dtype == torch.float32
out = torch.empty((2, 3), dtype=torch.float32)
returned = torch.div(input_tensor, float_other, out=out)
assert returned is out
assert torch.allclose(out, torch.tensor([[2.5, 1.25, 1.0], [-2.5, -1.25, -1.0]]))
assert torch.equal(out, float_result)
print("torch.div broadcasting tests passed")
