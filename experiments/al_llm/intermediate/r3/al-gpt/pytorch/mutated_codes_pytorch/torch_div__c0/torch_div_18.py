import torch
numerator = torch.tensor([7, -7, 7, -7], dtype=torch.int64)
denominator = torch.tensor([3, 3, -3, -3], dtype=torch.int64)
floor_result = torch.div(numerator, denominator, rounding_mode="floor")
trunc_result = torch.div(numerator, denominator, rounding_mode="trunc")
expected_floor = torch.tensor([2, -3, -3, 2], dtype=torch.int64)
expected_trunc = torch.tensor([2, -2, -2, 2], dtype=torch.int64)
assert floor_result.dtype == torch.int64
assert trunc_result.dtype == torch.int64
assert torch.equal(floor_result, expected_floor)
assert torch.equal(trunc_result, expected_trunc)
assert floor_result.shape == numerator.shape
assert trunc_result.shape == numerator.shape
assert floor_result[1].item() == -3
assert trunc_result[1].item() == -2
assert floor_result[2].item() == -3
assert trunc_result[2].item() == -2
assert torch.equal(numerator, torch.tensor([7, -7, 7, -7]))
assert torch.equal(denominator, torch.tensor([3, 3, -3, -3]))
print(floor_result)
print(trunc_result)
