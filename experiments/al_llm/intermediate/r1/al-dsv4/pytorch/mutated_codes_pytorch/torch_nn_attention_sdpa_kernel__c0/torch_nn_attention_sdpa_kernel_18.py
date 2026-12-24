import torch
import torch.nn.attention

torch.manual_seed(2)
batch = 1
heads = 8
length = 32
dim = 64

x = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
y = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
z = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")

with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z, is_causal=True)

print("causal output shape:", output.shape)
print("causal output dtype:", output.dtype)
print("causal output sum:", float(output.sum()))
print("causal output finite:", bool(torch.isfinite(output).all()))
assert output.shape == (batch, heads, length, dim)
