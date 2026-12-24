import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.manual_seed(3)
q = torch.randn(2, 2, 5, 12)
k = torch.randn(2, 2, 7, 12)
v = torch.randn(2, 2, 7, 12)
with sdpa_kernel([SDPBackend.MATH]):
    result = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=0.25)
reference = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, scale=0.25)
assert result.shape == (2, 2, 5, 12)
assert result.device == q.device
assert torch.isfinite(result).all().item()
torch.testing.assert_close(result, reference)
assert result.requires_grad is False
print("custom scale attention passed")
