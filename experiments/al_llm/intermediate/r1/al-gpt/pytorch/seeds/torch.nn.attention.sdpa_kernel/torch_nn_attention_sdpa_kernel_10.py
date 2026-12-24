import torch
import torch.nn.attention as attention

torch.manual_seed(2)

batch_size = 2
heads = 4
sequence_length = 16
head_dim = 32

query = torch.randn(batch_size, heads, sequence_length, head_dim)
key = torch.randn(batch_size, heads, sequence_length, head_dim)
value = torch.randn(batch_size, heads, sequence_length, head_dim)

blocked = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1)
attn_mask = torch.zeros(sequence_length, sequence_length).masked_fill(blocked, float("-inf"))

with attention.sdpa_kernel([attention.SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)
assert output.shape == query.shape
assert torch.isfinite(output).all()
