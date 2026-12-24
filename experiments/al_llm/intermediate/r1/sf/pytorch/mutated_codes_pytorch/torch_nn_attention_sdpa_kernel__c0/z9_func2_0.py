import torch

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu", requires_grad=True)
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu", requires_grad=True)
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu", requires_grad=True)

optimizer = torch.optim.Adam([x, y, z], lr=0.01)

try:
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output = torch.nn.functional.scaled_dot_product_attention(x, y, z)
except Exception:
    pass

loss = output.sum()
try:
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
except Exception:
    pass

assert output.shape == x.shape
assert output.dtype == x.dtype
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
