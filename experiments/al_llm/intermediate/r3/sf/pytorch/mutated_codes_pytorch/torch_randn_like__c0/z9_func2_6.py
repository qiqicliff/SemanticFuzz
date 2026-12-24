import torch
import torch.nn.functional as F

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")

try:
    noise = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    prob = F.softmax(noise, dim=-1)
except Exception:
    pass
