import torch
import torch.nn.attention

torch.manual_seed(0)
batch = 2
heads = 4
length = 16
dim = 32

x = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
y = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")
z = torch.randn(batch, heads, length, dim, dtype=torch.float32, device="cpu")

with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z)

assert output.shape == (batch, heads, length, dim)
print("shape:", output.shape)
print("dtype:", output.dtype)
print("sum:", float(output.sum()))
print("finite:", bool(torch.isfinite(output).all()))
