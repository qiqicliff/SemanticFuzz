import torch
import torch.nn.attention
torch.manual_seed(3)
x = torch.randn(2, 4, 8, 16, dtype=torch.float64, device="cpu")
y = torch.randn(2, 4, 8, 16, dtype=torch.float64, device="cpu")
z = torch.randn(2, 4, 8, 16, dtype=torch.float64, device="cpu")
mask = torch.ones(8, 8, dtype=torch.bool, device="cpu")
with torch.nn.attention.sdpa_kernel(torch.nn.attention._SDPBackend.MATH):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z, attn_mask=mask, scale=0.5)
print(output.shape)
print(output.dtype)
assert output.shape == x.shape
assert output.dtype == torch.float64
print(torch.sum(output).item())
print(torch.max(output).item())
print(torch.min(output).item())
print(torch.all(torch.isfinite(output)).item())
print(output.device)
print(output.requires_grad)
print(output.numel())
print("float64 done")
