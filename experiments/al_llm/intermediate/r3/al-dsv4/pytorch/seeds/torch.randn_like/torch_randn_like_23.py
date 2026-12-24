import torch

torch.manual_seed(0)
base = torch.randn(4, 4, dtype=torch.float32, device="cpu")
out = torch.randn_like(base, dtype=torch.float32, layout=torch.strided, device="cpu", requires_grad=False)
print(out.shape)
print(out.dtype)
print(out.device)
print(out.requires_grad)
print(torch.allclose(out, base))
print(out.stride())
print(out.is_contiguous())
