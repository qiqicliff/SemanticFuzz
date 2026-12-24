import torch
input_tensor = torch.tensor([[5.9, -5.9], [8.1, -8.1]], dtype=torch.float64)
other_tensor = torch.tensor([2.0, 4.0], dtype=torch.float64)
trunc_result = torch.div(input_tensor, other_tensor, rounding_mode="trunc")
floor_result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
expected_trunc = torch.tensor([[2.0, -1.0], [4.0, -2.0]], dtype=torch.float64)
expected_floor = torch.tensor([[2.0, -2.0], [4.0, -3.0]], dtype=torch.float64)
assert torch.equal(trunc_result, expected_trunc)
assert torch.equal(floor_result, expected_floor)
assert trunc_result.shape == (2, 2)
assert trunc_result.dtype == torch.float64
assert torch.equal(trunc_result[:, 0], torch.tensor([2.0, 4.0], dtype=torch.float64))
assert torch.equal(trunc_result[:, 1], torch.tensor([-1.0, -2.0], dtype=torch.float64))
assert floor_result[0, 1].item() == -2.0
assert trunc_result[0, 1].item() == -1.0
assert floor_result[1, 1].item() == -3.0
assert trunc_result[1, 1].item() == -2.0
print(input_tensor)
print(other_tensor)
print(trunc_result)
print(floor_result)
print("broadcasting and truncation verified")
