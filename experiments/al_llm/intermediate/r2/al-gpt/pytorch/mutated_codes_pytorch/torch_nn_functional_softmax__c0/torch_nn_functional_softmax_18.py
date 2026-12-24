import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1000.0, 0.0, 1000.0]])
output = F.softmax(input_data, dim=1, dtype=torch.float64)
print(output)
print(output.sum(dim=1))
print(output.dtype)
print(torch.isfinite(output).all().item())
print(output.argmax(dim=1).item())
