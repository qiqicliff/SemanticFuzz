import torch
import torch.nn.attention
x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
backend = torch.nn.attention._SDPBackend.MATH
scale = 0.25
with torch.nn.attention.sdpa_kernel([backend]):
    out = torch.nn.functional.scaled_dot_product_attention(
        x, y, z, dropout_p=0.0, scale=scale
    )
print(out.shape)
print(out.sum().item())
with torch.nn.attention.sdpa_kernel([backend]):
    out2 = torch.nn.functional.scaled_dot_product_attention(
        x, y, z, scale=scale
    )
print(out2.shape)
print(torch.allclose(out, out2))
assert out.shape == (2, 4, 16, 32)
assert out2.shape == (2, 4, 16, 32)
