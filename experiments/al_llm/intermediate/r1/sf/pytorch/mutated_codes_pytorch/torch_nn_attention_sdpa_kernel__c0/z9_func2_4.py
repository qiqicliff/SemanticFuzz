import torch

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

try:
    x_cat = torch.cat([x, x], dim=1)
    y_cat = torch.cat([y, y], dim=1)
    z_cat = torch.cat([z, z], dim=1)
    x_perm = torch.permute(x_cat, (0, 2, 1, 3))
    y_perm = torch.permute(y_cat, (0, 2, 1, 3))
    z_perm = torch.permute(z_cat, (0, 2, 1, 3))
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output = torch.nn.functional.scaled_dot_product_attention(x_perm, y_perm, z_perm)
except Exception:
    pass

assert output.shape == x_perm.shape
assert output.dtype == x_perm.dtype
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
