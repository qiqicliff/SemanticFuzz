import torch

input_tensor = torch.complex(torch.randn(3, 4).double(), torch.randn(3, 4).double())

try:
    output_tensor = torch.view_as_real(input_tensor)
except Exception:
    pass
