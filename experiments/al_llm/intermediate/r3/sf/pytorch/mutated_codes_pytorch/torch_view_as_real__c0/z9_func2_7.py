import torch

input_tensor = torch.complex(torch.randn(3, 4), torch.randn(3, 4))

try:
    path1 = torch.permute(torch.view_as_real(input_tensor), (1, 0, 2))
except Exception:
    pass

try:
    path2 = torch.view_as_real(torch.permute(input_tensor, (1, 0)))
except Exception:
    pass
