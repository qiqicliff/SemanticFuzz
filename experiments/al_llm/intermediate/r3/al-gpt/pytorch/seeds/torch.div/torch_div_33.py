import torch

input_tensor = torch.tensor([[5.0, -5.0, 8.0], [9.0, -9.0, 10.0]])
other_tensor = torch.tensor([2.0, 3.0, 4.0])
out_tensor = torch.empty((2, 3), dtype=torch.float32)
result = torch.div(input_tensor, other_tensor, rounding_mode="floor", out=out_tensor)
expected = torch.tensor([[2.0, -2.0, 2.0], [4.0, -3.0, 2.0]])
assert result is out_tensor
assert torch.equal(result, expected)
assert result.shape == (2, 3)

decimal_input = torch.tensor([3.2, -3.2, 5.9])
decimal_other = torch.tensor([1.5, 1.5, 2.0])
decimal_result = torch.div(decimal_input, decimal_other, rounding_mode="floor")
decimal_expected = torch.tensor([2.0, -3.0, 2.0])
assert torch.equal(decimal_result, decimal_expected)
assert decimal_result.dtype == torch.float32

print("broadcast and out tests passed")
