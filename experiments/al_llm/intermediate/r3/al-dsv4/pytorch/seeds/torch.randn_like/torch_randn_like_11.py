import torch
src = torch.randn(5, 5, dtype=torch.float32)
dst = torch.randn_like(src, dtype=torch.bfloat16, layout=torch.strided, device="cpu", requires_grad=False, memory_format=torch.preserve_format)
print(dst.shape)
print(dst.dtype)
print(dst.device)
assert dst.shape == src.shape
assert dst.dtype == torch.bfloat16
assert dst.device == torch.device("cpu")
assert dst.layout == torch.strided
assert not dst.requires_grad
print(dst)
