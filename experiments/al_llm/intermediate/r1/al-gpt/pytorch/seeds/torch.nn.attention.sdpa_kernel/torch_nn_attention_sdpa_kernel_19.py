import torch
import torch.nn.functional as F
import torch.nn.attention as attention

torch.manual_seed(3)
query = torch.randn(2, 3, 8, 16, dtype=torch.float32)
key = torch.randn(2, 3, 8, 16, dtype=torch.float32)
value = torch.randn(2, 3, 8, 16, dtype=torch.float32)
scale = 0.2
backend = attention.SDPBackend.MATH
with attention.sdpa_kernel([backend]):
    output = F.scaled_dot_product_attention(query, key, value, scale=scale, dropout_p=0.0)
assert output.shape == query.shape
assert output.dtype == torch.float32
assert torch.isfinite(output).all()
reference = F.scaled_dot_product_attention(query, key, value, scale=scale, dropout_p=0.0)
assert torch.allclose(output, reference)
assert output.abs().max() > 0
print("scaled attention test passed")
del reference
del output
