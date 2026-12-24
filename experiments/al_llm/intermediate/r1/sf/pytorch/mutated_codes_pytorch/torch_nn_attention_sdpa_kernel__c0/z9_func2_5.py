import torch

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

try:
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output1 = torch.nn.functional.scaled_dot_product_attention(x, y, z)
except Exception:
    pass

try:
    attn_weights = torch.nn.functional.softmax(x @ y.transpose(-2, -1) / (x.size(-1) ** 0.5), dim=-1)
    output2 = attn_weights @ z
except Exception:
    pass

assert output1.shape == output2.shape
assert output1.dtype == output2.dtype
assert torch.allclose(output1, output2, atol=1e-4)
assert not torch.isnan(output1).any()
assert not torch.isinf(output1).any()
