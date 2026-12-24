import torch

input_tensor = torch.tensor([True, False, True])
output_tensor = torch.neg(input_tensor.to(torch.int64))
expected = torch.tensor([-1, 0, -1])
assert torch.equal(output_tensor, expected)

print(output_tensor)
