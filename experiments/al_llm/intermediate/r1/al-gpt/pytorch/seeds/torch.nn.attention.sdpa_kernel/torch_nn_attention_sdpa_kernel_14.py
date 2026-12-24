import torch
import torch.nn.attention
import torch.nn.functional as F

torch.manual_seed(2)
batch, heads, length, width = 2, 2, 10, 8
q = torch.randn(batch, heads, length, width)
k = torch.randn(batch, heads, length, width)
v = torch.randn(batch, heads, length, width)
mask = torch.zeros(length, length)
mask[:, -2:] = float("-inf")
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
assert output.shape == q.shape
assert torch.isfinite(output).all()
assert output.dtype == q.dtype
assert output.device == q.device
assert output.abs().max() > 0
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    repeated = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
assert torch.allclose(output, repeated)
assert output.flatten().numel() == q.numel()
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
