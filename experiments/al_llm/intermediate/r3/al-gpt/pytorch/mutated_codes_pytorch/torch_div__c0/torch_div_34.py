import torch

numerator = torch.tensor([5.5, -5.5, 8.0, -8.0], dtype=torch.float64)
denominator = torch.tensor([2.0, 2.0, 3.0, 3.0], dtype=torch.float64)
actual = torch.div(numerator, denominator, rounding_mode="floor")
expected = torch.floor(numerator / denominator)
assert torch.equal(actual, expected)
assert actual.dtype == torch.float64

numerator = torch.tensor([0.0, 1.0, -1.0, 12.0], dtype=torch.float64)
denominator = torch.tensor([3.0, 3.0, 3.0, 5.0], dtype=torch.float64)
actual = torch.div(numerator, denominator, rounding_mode="floor")
expected = torch.tensor([0.0, 0.0, -1.0, 2.0], dtype=torch.float64)
assert torch.equal(actual, expected)
assert torch.isfinite(actual).all()

scalar_result = torch.div(torch.tensor(-10.0), 4.0, rounding_mode="floor")
assert scalar_result.item() == -3.0
print("float64 floor division tests passed")
