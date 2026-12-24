import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)

try:
    input_half = input_data.half()
    output = F.softmax(input_half, dim=1)
except Exception:
    pass
