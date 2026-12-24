import torch
input_tensor = torch.tensor([1, -2, 0, 7], dtype=torch.int64)
output_tensor = torch.neg(input_tensor)
expected = torch.tensor([-1, 2, 0, -7], dtype=torch.int64)
assert torch.equal(output_tensor, expected)
assert output_tensor.dtype == torch.int64
assert output_tensor.numel() == input_tensor.numel()
assert torch.equal(torch.neg(output_tensor), input_tensor)
assert output_tensor.shape == input_tensor.shape
