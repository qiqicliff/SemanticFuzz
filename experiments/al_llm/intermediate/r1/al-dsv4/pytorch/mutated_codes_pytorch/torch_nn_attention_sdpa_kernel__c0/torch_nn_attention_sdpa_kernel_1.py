import torch
import torch.nn.attention
q = torch.randn(3, 2, 8, 16, dtype=torch.float32, device="cpu")
k = torch.randn(3, 2, 8, 16, dtype=torch.float32, device="cpu")
v = torch.randn(3, 2, 8, 16, dtype=torch.float32, device="cpu")
mask = torch.tril(torch.ones(3, 2, 8, 8, dtype=torch.bool, device="cpu"))
backend = torch.nn.attention._SDPBackend.MATH
with torch.nn.attention.sdpa_kernel([backend]):
    out1 = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0.0
    )
with torch.nn.attention.sdpa_kernel([backend]):
    out2 = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, is_causal=True
    )
print(out1.shape, out2.shape)
print(torch.allclose(out1, out2, atol=1e-6))
print(out1.sum().item())
print(out2.sum().item())
assert out1.shape == (3, 2, 8, 16)
assert out2.shape == (3, 2, 8, 16)
