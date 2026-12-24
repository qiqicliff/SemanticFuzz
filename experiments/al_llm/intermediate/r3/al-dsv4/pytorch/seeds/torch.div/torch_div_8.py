import torch

input_tensor = torch.tensor([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]])
other_tensor = torch.tensor([2.0, 3.0, 4.0])
result = torch.div(input_tensor, other_tensor, rounding_mode="floor")
print("result:", result)

out_tensor = torch.empty_like(result)
torch.div(input_tensor, other_tensor, rounding_mode="trunc", out=out_tensor)
print("out:", out_tensor)

broadcast_shape = torch.broadcast_shapes(input_tensor.shape, other_tensor.shape)
print("broadcast_shape:", broadcast_shape)

expected = torch.floor(input_tensor / other_tensor)
print("matches_floor:", torch.equal(result, expected))

assert result.shape == broadcast_shape
assert result.dtype == torch.float32

print("shape_ok:", result.shape == broadcast_shape)
print("dtype_ok:", result.dtype == torch.float32)
print("done")
