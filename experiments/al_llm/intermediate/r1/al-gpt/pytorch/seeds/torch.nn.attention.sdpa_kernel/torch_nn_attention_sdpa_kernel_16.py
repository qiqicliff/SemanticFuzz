import torch
import torch.nn.functional as F
import torch.nn.attention as attention

torch.manual_seed(0)
query = torch.randn(2, 4, 16, 32, dtype=torch.float32)
key = torch.randn(2, 4, 16, 32, dtype=torch.float32)
value = torch.randn(2, 4, 16, 32, dtype=torch.float32)
backend = attention.SDPBackend.MATH
with attention.sdpa_kernel([backend]):
    output = F.scaled_dot_product_attention(query, key, value)
assert output.shape == query.shape
assert output.dtype == query.dtype
assert output.device.type == "cpu"
assert torch.isfinite(output).all()
with attention.sdpa_kernel([backend]):
    repeated = F.scaled_dot_product_attention(query, key, value)
assert torch.allclose(output, repeated)
del repeated
del output
print("basic attention test passed")
