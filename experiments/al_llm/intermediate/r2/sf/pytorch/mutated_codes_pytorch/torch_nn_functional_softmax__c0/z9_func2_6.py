import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)

try:
    x = torch.tanh(input_data)
    x = torch.clamp(x, -1.0, 1.0)
    output = F.softmax(x, dim=1)
except Exception:
    pass
