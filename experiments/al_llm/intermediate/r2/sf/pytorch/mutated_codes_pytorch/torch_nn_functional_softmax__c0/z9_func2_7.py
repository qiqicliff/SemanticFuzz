import torch
import torch.nn.functional as F

input_data = torch.tensor([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]], dtype=torch.float32)

try:
    output1 = F.softmax(input_data, dim=1)
except Exception:
    pass

try:
    exp_x = torch.exp(input_data)
    sum_exp = exp_x.sum(dim=1, keepdim=True)
    output2 = exp_x / sum_exp
except Exception:
    pass
