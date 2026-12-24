import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")

try:
    result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        result_amp = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass
