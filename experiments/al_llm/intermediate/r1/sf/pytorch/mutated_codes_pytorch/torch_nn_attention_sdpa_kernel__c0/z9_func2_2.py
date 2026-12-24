import torch

x = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
y = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")
z = torch.randn(2, 4, 16, 32, dtype=torch.float32, device="cpu")

try:
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output = torch.nn.functional.scaled_dot_product_attention(x, y, z)
except Exception:
    pass

try:
    torch.save(output, "temp_sdpa_output.pt")
    loaded_output = torch.load("temp_sdpa_output.pt")
except Exception:
    pass

try:
    with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
        output2 = torch.nn.functional.scaled_dot_product_attention(loaded_output, loaded_output, loaded_output)
except Exception:
    pass

assert output.shape == x.shape
assert output.dtype == x.dtype
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
