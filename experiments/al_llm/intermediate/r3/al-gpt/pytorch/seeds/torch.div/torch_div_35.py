import torch

input_tensor = torch.tensor([14, -14, 17, -17], dtype=torch.int32)
other_tensor = torch.tensor([4, 4, -5, -5], dtype=torch.int32)
out_tensor = torch.empty_like(input_tensor)
result = torch.div(input_tensor, other_tensor, rounding_mode="floor", out=out_tensor)
expected = torch.tensor([3, -4, -4, 3], dtype=torch.int32)
assert result is out_tensor
assert torch.equal(result, expected)
assert result.dtype == torch.int32

left = torch.tensor([21.0, -21.0, 1.0], dtype=torch.float32)
right = torch.tensor([4.0, 4.0, 2.0], dtype=torch.float32)
quotient = torch.div(left, right, rounding_mode="floor")
expected_quotient = torch.tensor([5.0, -6.0, 0.0], dtype=torch.float32)
assert torch.equal(quotient, expected_quotient)
assert quotient.numel() == 3

print("integer and float division tests passed")
