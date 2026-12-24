import torch

input_data = torch.tensor([0.0, 1.0, -1.0, 2.5, 10.0, -5.0])

try:
    softmax_out = torch.softmax(input_data, dim=0)
    result = torch.special.i0e(softmax_out)
except Exception:
    pass
