import torch
import torch.nn.functional as F
input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)
print("Output shape:", output.shape)
print("Row sums:", output.sum(dim=1))
assert torch.allclose(output.sum(dim=1), torch.ones(2, dtype=torch.float32))
assert torch.all((output >= 0) & (output <= 1))
print("Number of elements:", output.numel())
print(output)
