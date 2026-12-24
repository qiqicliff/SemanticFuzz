import torch

input_tensor = torch.tensor([[5.0, -10.0, 15.0], [20.0, -25.0, 30.0]])
other_tensor = 4.0
result = torch.div(input_tensor, other_tensor)
print("result:", result)

out_tensor = torch.empty_like(result)
torch.div(input_tensor, other_tensor, out=out_tensor)
print("out_equal:", torch.equal(result, out_tensor))

scaled = input_tensor / other_tensor
print("matches_division:", torch.equal(result, scaled))

print("shape:", result.shape)
print("dtype:", result.dtype)

assert result.shape == input_tensor.shape
assert result.dtype == torch.float32
assert torch.all(result == scaled)

print("all_checks_passed")
print("done")
