import torch
input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
torch.testing.assert_close(result, expected)
assert result.dtype == torch.float32
assert result.shape == input_tensor.shape
assert torch.all(other_tensor != 0)
assert torch.isfinite(result).all()
numerator = torch.tensor([1.0, 5.0, 10.0])
denominator = torch.tensor([2.0, 2.0, 4.0])
quotient = torch.div(numerator, denominator)
torch.testing.assert_close(quotient, torch.tensor([0.5, 2.5, 2.5]))
assert quotient.dtype == torch.float32
assert quotient[0].item() == 0.5
assert quotient[1].item() == 2.5
assert quotient[2].item() == 2.5
scalar_result = torch.div(torch.tensor(9.0), torch.tensor(4.0))
torch.testing.assert_close(scalar_result, torch.tensor(2.25))
assert scalar_result.ndim == 0
assert torch.isfinite(scalar_result)
