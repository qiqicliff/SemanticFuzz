import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))
output_tensor = torch.empty(3, 4, 2, dtype=torch.float32)

try:
    out1 = torch.view_as_real(input_tensor)
except Exception:
    pass

try:
    torch.view_as_real(input_tensor, out=output_tensor)
except Exception:
    pass
