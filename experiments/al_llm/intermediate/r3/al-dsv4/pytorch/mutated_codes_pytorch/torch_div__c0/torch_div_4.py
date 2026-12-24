import torch

input_tensor = torch.tensor([[9.0, -9.0], [7.0, -7.0]], dtype=torch.float32)
other_scalar = 2.0

floor_result = torch.div(input_tensor, other_scalar, rounding_mode="floor")
trunc_result = torch.div(input_tensor, other_scalar, rounding_mode="trunc")
print("floor:\n", floor_result)
print("trunc:\n", trunc_result)

out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_scalar, out=out_tensor)
print("out:\n", out_tensor)

true_result = torch.div(input_tensor, other_scalar)
print("true:\n", true_result)

print("floor shape:", floor_result.shape)
print("trunc shape:", trunc_result.shape)

print("input dtype:", input_tensor.dtype)
print("result dtype:", floor_result.dtype)
print("all finite:", torch.isfinite(floor_result).all().item())
