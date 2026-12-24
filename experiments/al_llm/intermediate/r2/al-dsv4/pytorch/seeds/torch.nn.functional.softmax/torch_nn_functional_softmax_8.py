import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output = F.softmax(input_data, dim=1)

print("Input:", input_data)
print("Output:", output)
print("Row sums:", output.sum(dim=1))

print("All in [0,1]:", ((output >= 0) & (output <= 1)).all().item())
