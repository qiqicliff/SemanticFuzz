import torch

input_tensor = torch.tensor([7.0, 8.0, 9.0, 10.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0, 3.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
expected = torch.tensor([3.0, 2.0, 2.0, 3.0], dtype=torch.float32)
assert torch.equal(result, expected)
assert result.dtype == torch.float32

negative_input = torch.tensor([-7.0, 7.0, -8.0], dtype=torch.float32)
negative_other = torch.tensor([2.0, -2.0, -3.0], dtype=torch.float32)
negative_result = torch.div(negative_input, negative_other, rounding_mode="floor")
negative_expected = torch.tensor([-4.0, -4.0, 2.0], dtype=torch.float32)
assert torch.equal(negative_result, negative_expected)
assert negative_result.shape == negative_input.shape

integer_result = torch.div(torch.tensor([11, -11]), 3, rounding_mode="floor")
integer_expected = torch.tensor([3, -4])
assert torch.equal(integer_result, integer_expected)
assert integer_result.dtype == torch.int64
print("floor division tests passed")
