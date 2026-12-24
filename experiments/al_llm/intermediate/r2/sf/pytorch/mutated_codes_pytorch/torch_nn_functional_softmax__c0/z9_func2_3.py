import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        output = F.softmax(input_data, dim=1)
except Exception:
    pass
