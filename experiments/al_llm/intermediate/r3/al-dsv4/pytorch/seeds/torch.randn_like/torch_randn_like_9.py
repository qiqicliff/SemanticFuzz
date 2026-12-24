import torch
base = torch.randn(2, 6)
out = torch.randn_like(base, dtype=torch.float64, layout=torch.strided, device="cpu", requires_grad=True, memory_format=torch.contiguous_format)
print(out.shape)
print(out.dtype)
print(out.requires_grad)
assert out.size() == base.size()
assert out.dtype == torch.float64
assert out.requires_grad
assert out.layout == torch.strided
assert out.device == torch.device("cpu")
print("done")
