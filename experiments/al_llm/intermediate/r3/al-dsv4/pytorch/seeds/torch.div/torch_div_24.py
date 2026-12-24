import torch

input_tensor = torch.tensor([7.0, -7.0, 9.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 2.0, 4.0], dtype=torch.float32)

result = torch.div(input_tensor, other_tensor, rounding_mode="floor")

expected = torch.tensor([3.0, -4.0, 2.0], dtype=torch.float32)

assert torch.equal(result, expected)

print("input:", input_tensor)
print("other:", other_tensor)
print("floor division result:", result)
print("dtype:", result.dtype)
print("shape:", result.shape)

another = torch.tensor([10.0, 20.0, 30.0], dtype=torch.float32)
divisor = torch.tensor([3.0, 4.0, 6.0], dtype=torch.float32)

another_result = torch.div(another, divisor, rounding_mode="floor")
print("another floor result:", another_result)
assert another_result.dtype == torch.float32
