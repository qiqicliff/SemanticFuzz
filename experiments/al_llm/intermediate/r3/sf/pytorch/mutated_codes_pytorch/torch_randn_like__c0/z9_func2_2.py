import torch

input_tensor = torch.randn(3, 4, 5, dtype=torch.float32, device="cpu")

try:
    result = torch.randn_like(input_tensor, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass

try:
    torch.save(result, "temp_tensor.pt")
    loaded = torch.load("temp_tensor.pt")
    result2 = torch.randn_like(loaded, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
except Exception:
    pass
