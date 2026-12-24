import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.manual_seed(2)
q = torch.randn(1, 2, 10, 16)
k = torch.randn(1, 2, 10, 16)
v = torch.randn(1, 2, 10, 16)
with sdpa_kernel([SDPBackend.MATH]):
    result = F.scaled_dot_product_attention(q, k, v, is_causal=True)
reference = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert result.shape == q.shape
assert result.dtype == torch.float32
assert torch.isfinite(result).all().item()
torch.testing.assert_close(result, reference)
assert result.abs().max().item() > 0
print("causal attention passed")
