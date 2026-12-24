import torch
import torch.nn.attention
import torch.nn.functional as F

torch.manual_seed(0)
batch, heads, length, width = 2, 4, 16, 32
q = torch.randn(batch, heads, length, width)
k = torch.randn(batch, heads, length, width)
v = torch.randn(batch, heads, length, width)
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(q, k, v)
assert output.shape == q.shape
assert output.dtype == q.dtype
assert output.device == q.device
assert torch.isfinite(output).all()
assert output.is_contiguous()
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    repeated = F.scaled_dot_product_attention(q, k, v)
assert torch.allclose(output, repeated)
assert torch.equal(output, repeated)
assert output.abs().max() > 0
assert not torch.isnan(output).any()
