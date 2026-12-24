import torch
import torch.nn.attention

torch.manual_seed(3)
batch = 2
heads = 4
length = 16
dim = 32

x = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
y = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
z = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
mask = torch.tril(torch.ones(batch, 1, length, length, dtype=torch.float32)).bool()

with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z, attn_mask=mask)

print("mask dtype:", mask.dtype)
print("output shape:", output.shape)
print("output finite:", bool(torch.isfinite(output).all()))
print("output sum:", float(output.sum()))
