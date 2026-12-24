import torch
import torch.nn.attention
torch.manual_seed(0)
x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
backend = [torch.nn.attention._SDPBackend.MATH]
with torch.nn.attention.sdpa_kernel(backend):
    output = torch.nn.functional.scaled_dot_product_attention(x, y, z)
print(output.shape)
print(output.dtype)
assert output.shape == (2, 4, 16, 32)
assert output.dtype == torch.float32
print(torch.sum(output).item())
print(torch.max(output).item())
print(torch.min(output).item())
print(output.is_contiguous())
print(output.stride())
print(output.numel())
print(output.requires_grad)
print("done")
