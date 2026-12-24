import torch

input_tensor = torch.tensor([1.0, -2.0, 3.5, -4.2])

try:
    output_tensor = torch.neg(input_tensor)
except Exception:
    pass

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        output_amp = torch.neg(input_tensor)
except Exception:
    pass
