import torch
import torch.nn.attention
torch.manual_seed(1)
x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
mask = torch.zeros(16, 16, dtype=torch.float32, device="cpu")
scale = 0.125
backend = [torch.nn.attention._SDPBackend.MATH]
with torch.nn.attention.sdpa_kernel(backend):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z, attn_mask=mask, dropout_p=0.0, scale=scale)
print(output.shape)
assert output.shape == x.shape
assert output.dtype == torch.float32
print(torch.mean(output).item())
print(torch.std(output).item())
print(torch.all(torch.isfinite(output)).item())
print(output.is_floating_point())
print(output.size(0))
print(output.size(1))
print("ok")
