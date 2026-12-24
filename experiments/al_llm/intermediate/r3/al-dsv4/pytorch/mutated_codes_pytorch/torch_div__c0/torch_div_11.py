import torch

input_tensor = torch.tensor([1.0, 2.0, 3.0])
other_tensor = torch.tensor([[2.0], [4.0]])
result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
print("floor_result:", result)

out_tensor = torch.empty_like(result)
torch.div(input_tensor, other_tensor, rounding_mode="floor", out=out_tensor)
print("out_equal:", torch.equal(result, out_tensor))

expected = torch.floor(input_tensor / other_tensor)
print("matches_floor:", torch.equal(result, expected))

print("shape:", result.shape)
print("dtype:", result.dtype)

assert result.shape == (2, 3)
assert result.dtype == torch.float32
assert torch.equal(result, expected)

print("floor_ok")
print("done")
