import torch
import torch.nn.attention
import torch.nn.functional as F
x = torch.randn(2, 4, 8, 16, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 8, 16, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 8, 16, dtype=torch.float32, device="cpu")
mask = torch.ones(2, 4, 8, 8, dtype=torch.bool, device="cpu")
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(x, y, z, attn_mask=mask)
assert output.shape == (2, 4, 8, 16)
assert output.dtype == torch.float32
print(output.shape)
print(output.dtype)
print(output.sum())
_ = output.detach()
print("done")
assert output.dim() == 4
print(output.numel())
_ = output + 1
print("finished")
print("ok")
