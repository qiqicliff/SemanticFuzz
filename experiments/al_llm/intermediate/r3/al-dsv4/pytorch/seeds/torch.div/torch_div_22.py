import torch
input_tensor = torch.tensor([5.0, -5.0, 7.0, -7.0], dtype=torch.float32)
other_scalar = 2.0
result_default = torch.div(input_tensor, other_scalar)
print("default:", result_default)

expected_default = torch.tensor([2.5, -2.5, 3.5, -3.5], dtype=torch.float32)
assert torch.allclose(result_default, expected_default)

out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_scalar, rounding_mode="trunc", out=out_tensor)
print("trunc:", out_tensor)

expected_trunc = torch.tensor([2.0, -2.0, 3.0, -3.0], dtype=torch.float32)
assert torch.allclose(out_tensor, expected_trunc)

out_tensor2 = torch.empty_like(input_tensor)
torch.div(input_tensor, other_scalar, rounding_mode="floor", out=out_tensor2)
print("floor:", out_tensor2)

expected_floor = torch.tensor([2.0, -3.0, 3.0, -4.0], dtype=torch.float32)
assert torch.allclose(out_tensor2, expected_floor)
print("all tests passed")
