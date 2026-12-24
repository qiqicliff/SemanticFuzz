import torch

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

try:
    x_norm = torch.nn.functional.layer_norm(x, x.shape[1:])
    y_norm = torch.nn.functional.layer_norm(y, y.shape[1:])
    z_norm = torch.nn.functional.layer_norm(z, z.shape[1:])
    x_relu = torch.nn.functional.relu(x_norm)
    y_relu = torch.nn.functional.relu(y_norm)
    z_relu = torch.nn.functional.relu(z_norm)
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output = torch.nn.functional.scaled_dot_product_attention(x_relu, y_relu, z_relu)
    output_pool = torch.mean(output, dim=-1, keepdim=True)
except Exception:
    pass

assert output.shape == x_relu.shape
assert output.dtype == x_relu.dtype
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
