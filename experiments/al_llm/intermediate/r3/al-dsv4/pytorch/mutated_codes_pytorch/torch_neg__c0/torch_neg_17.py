import torch
input_tensor = torch.tensor([2, -3, 5, -7])
output_tensor = torch.empty_like(input_tensor)
torch.neg(input_tensor, out=output_tensor)
expected_tensor = torch.tensor([-2, 3, -5, 7])
assert output_tensor.dtype == input_tensor.dtype
assert torch.equal(output_tensor, expected_tensor)
print(output_tensor)
print("test passed")
