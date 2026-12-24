import torch
import torch.nn.attention
from torch.nn.functional import scaled_dot_product_attention
x = torch.randn(4, 8, 32, 64, dtype=torch.float32, device="cpu")
y = torch.randn(4, 8, 32, 64, dtype=torch.float32, device="cpu")
z = torch.randn(4, 8, 32, 64, dtype=torch.float32, device="cpu")
backend = torch.nn.attention._SDPBackend.MATH
def attention_with_backend(q, k, v):
    with torch.nn.attention.sdpa_kernel([backend]):
        return scaled_dot_product_attention(q, k, v, scale=0.125)
o1 = attention_with_backend(x, y, z)
o2 = attention_with_backend(y, z, x)
o3 = attention_with_backend(z, x, y)
print(o1.shape, o2.shape, o3.shape)
print(o1.dtype, o2.dtype, o3.dtype)
print(o1.sum().item())
print(o2.sum().item())
print(o3.sum().item())
assert o1.shape == (4, 8, 32, 64)
assert o2.shape == (4, 8, 32, 64)
assert o3.shape == (4, 8, 32, 64)
