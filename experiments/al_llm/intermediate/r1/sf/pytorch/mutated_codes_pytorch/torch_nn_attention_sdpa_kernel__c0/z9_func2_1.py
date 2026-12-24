import torch

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu", requires_grad=True)
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu", requires_grad=True)
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu", requires_grad=True)

try:
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output = torch.nn.functional.scaled_dot_product_attention(x, y, z)
except Exception:
    pass

try:
    grads = torch.autograd.grad(output.sum(), [x, y, z], create_graph=True)
except Exception:
    pass

assert output.shape == x.shape
assert output.dtype == x.dtype
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
