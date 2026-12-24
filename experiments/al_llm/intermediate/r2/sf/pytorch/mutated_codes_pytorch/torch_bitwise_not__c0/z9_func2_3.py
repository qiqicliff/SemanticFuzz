import torch
import torch.amp

input_tensor = torch.tensor([1, -2, 3, 0], dtype=torch.float32)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        result = torch.bitwise_not(input_tensor.to(torch.int32))
except Exception:
    pass
