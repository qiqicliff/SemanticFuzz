import torch
import torch.nn.functional as F
import torch.nn.attention as attention

torch.manual_seed(2)
query = torch.randn(3, 2, 10, 16, dtype=torch.float32)
key = torch.randn(3, 2, 10, 16, dtype=torch.float32)
value = torch.randn(3, 2, 10, 16, dtype=torch.float32)
backend = attention.SDPBackend.MATH
with attention.sdpa_kernel([backend]):
    output = F.scaled_dot_product_attention(query, key, value, is_causal=True)
assert output.shape == query.shape
assert output.dtype == query.dtype
assert torch.isfinite(output).all()
unrestricted = F.scaled_dot_product_attention(query, key, value)
assert unrestricted.shape == output.shape
assert not torch.allclose(output, unrestricted)
assert output.device.type == "cpu"
del unrestricted
print("causal attention test passed")
del output
