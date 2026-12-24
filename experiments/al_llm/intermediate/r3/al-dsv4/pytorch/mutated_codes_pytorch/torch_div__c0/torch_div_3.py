import torch

input_tensor = torch.arange(10, dtype=torch.float32)
other_scalar = 3.0

result = torch.div(input_tensor, other_scalar)
print("result:", result)

out_tensor = torch.empty(10, dtype=torch.float32)
torch.div(input_tensor, other_scalar, out=out_tensor)
print("out tensor:", out_tensor)

print("same storage:", torch.equal(result, out_tensor))

rounding_mode = "trunc"
trunc_result = torch.div(input_tensor, other_scalar, rounding_mode=rounding_mode)
print("trunc result:", trunc_result)

print("dtype:", trunc_result.dtype)
print("shape:", trunc_result.shape)
floor_result = torch.div(input_tensor, other_scalar, rounding_mode="floor")
print("floor result:", floor_result)
print("all close:", torch.allclose(trunc_result, floor_result))
