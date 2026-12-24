import torch

input_tensor = torch.tensor([5.0, -5.0, 3.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)

out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, rounding_mode="floor", out=out_tensor)

expected = torch.tensor([2.0, -3.0, 1.0], dtype=torch.float32)
assert torch.equal(out_tensor, expected)

print("input:", input_tensor)
print("other:", other_tensor)
print("out:", out_tensor)
print("out dtype:", out_tensor.dtype)

out_tensor2 = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, rounding_mode="trunc", out=out_tensor2)
expected2 = torch.tensor([2.0, -2.0, 1.0], dtype=torch.float32)
assert torch.equal(out_tensor2, expected2)

print("trunc out:", out_tensor2)
print("done")
