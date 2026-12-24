import torch

numerator = torch.tensor([7.0, -7.0, 8.0, -8.0])
denominator = torch.tensor([2.0, 2.0, -3.0, -3.0])
result = torch.div(numerator, denominator, rounding_mode="trunc")
expected = torch.tensor([3.0, -3.0, -2.0, 2.0])
assert torch.equal(result, expected)
assert result.dtype == numerator.dtype
assert result.shape == numerator.shape

positive_values = torch.tensor([1.9, 2.9, 3.9])
positive_divisors = torch.ones(3)
positive_result = torch.div(positive_values, positive_divisors, rounding_mode="trunc")
assert torch.equal(positive_result, torch.tensor([1.0, 2.0, 3.0]))

scalar_result = torch.div(torch.tensor([-5.0, 5.0]), 2, rounding_mode="trunc")
scalar_expected = torch.tensor([-2.0, 2.0])
assert torch.equal(scalar_result, scalar_expected)
assert torch.isfinite(result).all()
print("truncation tests passed")
