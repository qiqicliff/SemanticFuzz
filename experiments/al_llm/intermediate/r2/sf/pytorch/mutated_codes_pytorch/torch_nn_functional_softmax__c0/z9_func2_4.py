import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)
output_ref = torch.empty_like(input_data)

try:
    output1 = F.softmax(input_data, dim=1)
except Exception:
    pass

try:
    output2 = F.softmax(input_data, dim=1, out=output_ref)
except Exception:
    pass
