import torch

numerator = torch.tensor([7.0, -7.0, 8.0, -8.0])
denominator = torch.tensor([2.0, 2.0, -3.0, -3.0])
result = torch.div(numerator, denominator, rounding_mode="floor")
expected = torch.tensor([3.0, -4.0, -3.0, 2.0])
assert torch.equal(result, expected)
assert result.dtype == torch.float32
assert result.shape == (4,)

values = torch.tensor([-1.2, 1.2, -2.8, 2.8])
ones = torch.ones_like(values)
rounded = torch.div(values, ones, rounding_mode="floor")
assert torch.equal(rounded, torch.tensor([-2.0, 1.0, -3.0, 2.0]))

scalar_result = torch.div(torch.tensor([-5.0, 5.0]), 2, rounding_mode="floor")
scalar_expected = torch.tensor([-3.0, 2.0])
assert torch.equal(scalar_result, scalar_expected)
assert torch.isfinite(result).all()
print("floor division tests passed")
