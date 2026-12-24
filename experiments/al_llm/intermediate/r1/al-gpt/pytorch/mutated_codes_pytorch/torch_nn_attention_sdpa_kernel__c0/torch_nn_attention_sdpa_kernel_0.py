import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.manual_seed(0)
q = torch.randn(2, 4, 16, 32)
k = torch.randn(2, 4, 16, 32)
v = torch.randn(2, 4, 16, 32)
with sdpa_kernel([SDPBackend.MATH]):
    result = F.scaled_dot_product_attention(q, k, v)
reference = F.scaled_dot_product_attention(q, k, v)
assert result.shape == q.shape
assert result.dtype == q.dtype
assert result.device.type == "cpu"
assert torch.isfinite(result).all().item()
torch.testing.assert_close(result, reference)
print("math backend passed")
