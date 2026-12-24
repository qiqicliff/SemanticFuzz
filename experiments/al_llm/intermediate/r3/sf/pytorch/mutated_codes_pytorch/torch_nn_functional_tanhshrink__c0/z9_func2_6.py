import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)

try:
    out1 = F.tanhshrink(input_data)
    out2 = input_data - torch.tanh(input_data)
except Exception:
    pass
