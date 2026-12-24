import torch

a = torch.tensor([-7, 7, -5, 5], dtype=torch.int64)
b = torch.tensor([2, 2, 2, 2], dtype=torch.int64)

trunc_result = torch.div(a, b, rounding_mode="trunc")

print("trunc_result:", trunc_result)

expected_trunc = torch.tensor([-3, 3, -2, 2], dtype=torch.int64)
assert torch.equal(trunc_result, expected_trunc)

floor_result = torch.div(a, b, rounding_mode="floor")

print("floor_result:", floor_result)

expected_floor = torch.tensor([-4, 3, -3, 2], dtype=torch.int64)
assert torch.equal(floor_result, expected_floor)

assert trunc_result.dtype == torch.int64
assert floor_result.dtype == torch.int64

print("rounding modes ok")
