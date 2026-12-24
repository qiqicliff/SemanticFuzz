import torch
input_tensor = torch.tensor([-7.5, 7.5, -7.0, 7.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float32)
true_result = torch.div(input_tensor, other_tensor)
true_expected = torch.tensor([-3.75, 3.75, -3.5, 3.5])
torch.testing.assert_close(true_result, true_expected)
floor_result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
floor_expected = torch.tensor([-4.0, 3.0, -4.0, 3.0])
torch.testing.assert_close(floor_result, floor_expected)
trunc_result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")
trunc_expected = torch.tensor([-3.0, 3.0, -3.0, 3.0])
torch.testing.assert_close(trunc_result, trunc_expected)
assert true_result[0].item() == -3.75
assert floor_result[0].item() == -4.0
assert trunc_result[0].item() == -3.0
assert true_result.dtype == torch.float32
assert floor_result.shape == input_tensor.shape
assert trunc_result.shape == input_tensor.shape
assert torch.isfinite(true_result).all()
assert torch.isfinite(floor_result).all()
assert torch.isfinite(trunc_result).all()
