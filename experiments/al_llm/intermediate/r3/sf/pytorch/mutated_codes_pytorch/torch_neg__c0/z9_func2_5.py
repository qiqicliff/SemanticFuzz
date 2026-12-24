import torch

input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])

try:
    softmax_output = torch.softmax(input_tensor, dim=0)
except Exception:
    pass

try:
    final_output = torch.neg(softmax_output)
except Exception:
    pass
