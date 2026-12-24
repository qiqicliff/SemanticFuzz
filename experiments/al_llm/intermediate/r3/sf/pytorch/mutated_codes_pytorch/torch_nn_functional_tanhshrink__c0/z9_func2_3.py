import torch
import torch.nn.functional as F

input_data = torch.tensor([[-1.0, 0.0, 1.0], [0.5, -0.5, 2.0]], dtype=torch.float32)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        output = F.tanhshrink(input_data)
except Exception:
    pass
