import torch
input_tensor = torch.tensor([[1, -2], [0, 4]], dtype=torch.int64)
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([[-1, 2], [0, -4]], dtype=torch.int64)
assert torch.equal(output_tensor, expected)
assert output_tensor.shape == input_tensor.shape
assert output_tensor.dtype == input_tensor.dtype
assert torch.equal(torch.neg(output_tensor), input_tensor)
print(output_tensor)
