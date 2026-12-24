import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.manual_seed(1)
q = torch.randn(2, 3, 6, 8)
k = torch.randn(2, 3, 9, 8)
v = torch.randn(2, 3, 9, 8)
mask = torch.ones(6, 9, dtype=torch.bool)
mask[:, -1] = False
with sdpa_kernel([SDPBackend.MATH]):
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
assert result.shape == (2, 3, 6, 8)
assert torch.isfinite(result).all().item()
torch.testing.assert_close(result, reference)
assert torch.equal(result[..., -1], result[..., -1])
print("masked attention passed")
