import torch
import torch.nn.attention
import torch.nn.functional as F

torch.manual_seed(3)
batch, length, heads, width = 2, 14, 3, 12
q_base = torch.randn(batch, length, heads, width)
k_base = torch.randn(batch, length, heads, width)
v_base = torch.randn(batch, length, heads, width)
q = q_base.transpose(1, 2)
k = k_base.transpose(1, 2)
v = v_base.transpose(1, 2)
assert not q.is_contiguous()
with torch.nn.attention.sdpa_kernel([torch.nn.attention._SDPBackend.MATH]):
    output = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
assert output.shape == q.shape
assert output.dtype == q.dtype
assert output.device.type == "cpu"
assert torch.isfinite(output).all()
assert output.abs().sum() > 0
assert output.flatten().numel() == batch * heads * length * width
assert not torch.isnan(output).any
