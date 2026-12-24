import torch

input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)

result = torch.div(input_tensor, other_tensor)

print("result:", result)
print("dtype:", result.dtype)
print("shape:", result.shape)

expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
print("matches expected:", torch.equal(result, expected))

scalar_result = torch.div(input_tensor, 2.0)
print("scalar result:", scalar_result)

print("all positive:", torch.all(result > 0))
print("max:", result.max().item())
print("min:", result.min().item())

sum_result = torch.sum(result)
print("sum:", sum_result.item())
