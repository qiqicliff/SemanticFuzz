import torch
import torch.nn.attention
import torch.nn.functional as F

torch.manual_seed(0)

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(x, y, z, dropout_p=0.1)

print(output.shape)
print(output.dtype)

assert output.shape == (2, 4, 16, 32)
assert output.dtype == torch.float32

print(output.sum().item())
print("done")
