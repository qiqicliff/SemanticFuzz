import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)

try:
    softmax_out = F.softmax(input_data, dim=1)
    output = F.tanhshrink(softmax_out)
except Exception:
    pass
