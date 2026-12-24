import torch
import torch.nn.functional as F
import torch.nn.attention as attention

torch.manual_seed(1)
query = torch.randn(1, 2, 12, 24, dtype=torch.float32)
key = torch.randn(1, 2, 12, 24, dtype=torch.float32)
value = torch.randn(1, 2, 12, 24, dtype=torch.float32)
allowed = torch.ones((1, 1, 12, 12), dtype=torch.bool)
allowed[..., -2:] = False
backend = attention.SDPBackend.MATH
with attention.sdpa_kernel([backend]):
    output = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
assert output.shape == query.shape
assert output.dtype == torch.float32
assert torch.isfinite(output).all()
reference = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
assert torch.allclose(output, reference)
assert output.abs().sum() > 0
print("masked attention test passed")
del reference
del output
