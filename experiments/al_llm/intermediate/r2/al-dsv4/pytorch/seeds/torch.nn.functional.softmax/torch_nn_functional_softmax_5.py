import torch
import torch.nn.functional as F
input_data = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
output = F.softmax(input_data, dim=-1)
print("Input shape:", input_data.shape)
print("Output shape:", output.shape)
print("Output:", output)
print("Last dim sums:", output.sum(dim=-1))
expected = torch.ones_like(output.sum(dim=-1))
print("Sums to 1:", torch.allclose(output.sum(dim=-1), expected))
print("Element range ok:", bool((output >= 0).all() and (output <= 1).all()))
