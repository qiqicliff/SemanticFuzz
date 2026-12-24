import torch

base = torch.randn(2, 4, dtype=torch.float32, device="cpu")
out = torch.randn_like(base, dtype=torch.float64, layout=torch.strided, device="cpu", requires_grad=True, memory_format=torch.contiguous_format)
print(out.shape)
print(out.dtype)
print(out.requires_grad)
print(out.layout)
print(out.device)
assert out.shape == base.shape
assert out.dtype == torch.float64
assert out.requires_grad
print("done")
