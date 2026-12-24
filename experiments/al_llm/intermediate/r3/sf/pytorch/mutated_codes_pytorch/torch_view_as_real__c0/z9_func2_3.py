import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        output_tensor = torch.view_as_real(input_tensor)
except Exception:
    pass
