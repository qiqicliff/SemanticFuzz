import torch
import torch.nn.attention as attention

torch.manual_seed(1)

batch_size = 2
heads = 4
sequence_length = 16
head_dim = 32

query = torch.randn(batch_size, heads, sequence_length, head_dim, requires_grad=True)
key = torch.randn(batch_size, heads, sequence_length, head_dim, requires_grad=True)
value = torch.randn(batch_size, heads, sequence_length, head_dim, requires_grad=True)

with attention.sdpa_kernel([attention.SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(query, key, value)

loss = output.square().mean()
loss.backward()

assert output.shape == query.shape
assert query.grad is not None
assert key.grad is not None
assert value.grad is not None
assert torch.isfinite(query.grad).all() and torch.isfinite(key.grad).all() and torch.isfinite(value.grad).all()
