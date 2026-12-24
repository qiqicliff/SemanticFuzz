import torch
import torch.fx

def sdpa_func(x, y, z):
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        return torch.nn.functional.scaled_dot_product_attention(x, y, z)

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

try:
    traced = torch.fx.symbolic_trace(sdpa_func)
except Exception:
    pass

try:
    output = traced(x, y, z)
except Exception:
    pass

assert output.shape == x.shape
assert output.dtype == x.dtype
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
