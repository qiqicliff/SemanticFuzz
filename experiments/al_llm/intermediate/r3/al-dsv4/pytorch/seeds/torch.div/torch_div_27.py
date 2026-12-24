import torch

input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 2.0, 2.0, 2.0], dtype=torch.float32)

out_tensor = torch.empty(4, dtype=torch.float32)
torch.div(input_tensor, other_tensor, out=out_tensor)

expected = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=torch.float32)
assert torch.equal(out_tensor, expected)

print("default division:", out_tensor)

neg_input = torch.tensor([-1.0, -2.0, -3.0, -4.0], dtype=torch.float32)
neg_out = torch.empty(4, dtype=torch.float32)
torch.div(neg_input, other_tensor, rounding_mode="floor", out=neg_out)

expected_floor = torch.tensor([-1.0, -1.0, -2.0, -2.0], dtype=torch.float32)
assert torch.equal(neg_out, expected_floor)

print("floor division with negatives:", neg_out)

print("all assertions passed")
