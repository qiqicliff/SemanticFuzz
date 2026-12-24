import torch
import torch.nn.attention as attention

torch.manual_seed(3)

batch_size = 2
heads = 4
sequence_length = 16
head_dim = 32

query = torch.randn(batch_size, heads, sequence_length, head_dim)
key = torch.randn(batch_size, heads, sequence_length, head_dim)
value = torch.randn(batch_size, heads, sequence_length, head_dim)

with attention.sdpa_kernel([attention.SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=True, scale=0.25)

assert output.shape == query.shape
assert output.dtype == query.dtype
assert torch.isfinite(output).all()
assert output.device.type == "cpu"
