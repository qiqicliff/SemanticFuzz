import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)

print("input:", input_tensor)
print("other:", other_tensor)
print("result:", result)
print("dtype:", result.dtype)
print("shape:", result.shape)

expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
assert torch.allclose(result, expected)
assert result.dtype == torch.float32

scalar_tensor = torch.tensor(2.0, dtype=torch.float32)
scalar_result = torch.div(input_tensor, scalar_tensor)
print("scalar_result:", scalar_result)
print("scalar_result dtype:", scalar_result.dtype)
print("basic division ok")
assert result.numel() == 3
print("done")
