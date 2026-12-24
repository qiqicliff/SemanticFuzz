import torch
import torch.nn.attention
torch.manual_seed(2)
x = torch.randn(2, 4, 8, 16, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 8, 16, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 8, 16, dtype=torch.float32, device="cpu")
backend = [torch.nn.attention._SDPBackend.MATH]
with torch.nn.attention.sdpa_kernel(backend):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z, is_causal=True)
print(output.shape)
assert output.shape == x.shape
assert output.dtype == torch.float32
print(output.size(2))
print(output.size(3))
print(torch.all(torch.isfinite(output)).item())
print(torch.sum(output).item())
print(torch.mean(output).item())
print(output.is_cuda)
print(output.device)
print(output.requires_grad)
print("causal done")
