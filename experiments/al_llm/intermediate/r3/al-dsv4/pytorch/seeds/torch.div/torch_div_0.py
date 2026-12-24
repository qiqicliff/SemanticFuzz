import torch
input_tensor = torch.tensor([4.0, 6.0, 8.0], dtype=torch.float32)
other_tensor = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
result = torch.div(input_tensor, other_tensor)
print(result)
expected = torch.tensor([2.0, 2.0, 2.0], dtype=torch.float32)
assert torch.equal(result, expected)
assert result.dtype == torch.float32
assert result.shape == input_tensor.shape
scalar_result = torch.div(input_tensor, 2.0)
print(scalar_result)
expected_scalar = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float32)
assert torch.equal(scalar_result, expected_scalar)
out_tensor = torch.empty_like(input_tensor)
torch.div(input_tensor, other_tensor, out=out_tensor)
print(out_tensor)
assert torch.equal(out_tensor, expected)
reverse_result = torch.div(other_tensor, input_tensor)
print(reverse_result)
assert reverse_result[0].item() == 0.5
assert reverse_result[1].item() == 0.5
assert reverse_result[2].item() == 0.5
print("all true division checks passed")
