import torch
torch.set_default_dtype(torch.float64)
numerators = torch.tensor([-7, 7, 8, -8], dtype=torch.int64)
denominators = torch.tensor([3, -3, -3, 3], dtype=torch.int64)
quotient = torch.div(numerators, denominators)
assert quotient.dtype == torch.float64
expected = torch.tensor([-7.0 / 3.0, -7.0 / 3.0, -8.0 / 3.0, -8.0 / 3.0])
assert torch.allclose(quotient, expected)
assert quotient.shape == numerators.shape
floor_result = torch.div(numerators, denominators, rounding_mode="floor")
assert torch.equal(floor_result, torch.tensor([-3, -3, -3, -3]))
trunc_result = torch.div(numerators, denominators, rounding_mode="trunc")
assert torch.equal(trunc_result, torch.tensor([-2, -2, -2, -2]))
float_values = torch.tensor([-7.5, 7.5], dtype=torch.float32)
float_div = torch.div(float_values, torch.tensor([2.0, 3.0]))
assert float_div.dtype == torch.float32
assert torch.allclose(float_div, torch.tensor([-3.75, 2.5]))
out = torch.empty_like(float_div)
torch.div(float_values, torch.tensor([2.0, 3.0]), out=out)
assert torch.allclose(out, float_div)
assert torch.equal(out, float_div)
assert torch.isfinite(out).all()
print("torch.div dtype and rounding tests passed")
