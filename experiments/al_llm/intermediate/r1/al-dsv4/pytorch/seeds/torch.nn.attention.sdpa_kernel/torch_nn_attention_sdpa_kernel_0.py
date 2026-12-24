import torch
import torch.nn.attention
x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
scale = 0.25
backend = torch.nn.attention._SDPBackend.MATH
def run_attention(q, k, v, scale):
    with torch.nn.attention.sdpa_kernel([backend]):
        out = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, scale=scale
        )
    return out
result1 = run_attention(x, y, z, scale)
result2 = run_attention(y, z, x, scale)
result3 = run_attention(z, x, y, scale)
print(result1.shape, result2.shape, result3.shape)
print(result1.sum().item())
print(result2.sum().item())
print(result3.sum().item())
assert result1.shape == (2, 4, 16, 32)
