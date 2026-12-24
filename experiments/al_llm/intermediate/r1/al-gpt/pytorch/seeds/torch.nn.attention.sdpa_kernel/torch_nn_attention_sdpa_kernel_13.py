import torch
import torch.nn.attention
import torch.nn.functional as F

torch.manual_seed(1)
batch, heads, length, width = 1, 2, 12, 16
q = torch.randn(batch, heads, length, width)
k = torch.randn(batch, heads, length, width)
v = torch.randn(batch, heads, length, width)
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert output.shape == (batch, heads, length, width)
assert output.dtype == torch.float32
assert torch.isfinite(output).all()
assert output.device.type == "cpu"
assert output.size(-1) == width
assert output.size(-2) == length
assert output.flatten().numel() == batch * heads * length * width
assert output.abs().sum() > 0
assert not torch.isnan(output).any()
assert not torch.isinf(output).any()
assert output.requires_grad is False
