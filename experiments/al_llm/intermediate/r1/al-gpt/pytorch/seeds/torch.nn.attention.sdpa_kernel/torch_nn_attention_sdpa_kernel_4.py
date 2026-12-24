import torch
import torch.nn.attention as attention

torch.manual_seed(0)
batch, heads, length, dim = 2, 4, 16, 32
q = torch.randn(batch, heads, length, dim)
k = torch.randn(batch, heads, length, dim)
v = torch.randn(batch, heads, length, dim)

with attention.sdpa_kernel([attention._SDPBackend.MATH]):
    actual = torch.nn.functional.scaled_dot_product_attention(q, k, v)

scores = q @ k.transpose(-2, -1) / (dim ** 0.5)
expected = torch.softmax(scores, dim=-1) @ v
assert actual.shape == (batch, heads, length, dim)
assert torch.isfinite(actual).all()
assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
q_short = q[:, :, :8]
with attention.sdpa_kernel([attention._SDPBackend.MATH]):
    short_output = torch.nn.functional.scaled_dot_product_attention(q_short, k, v)
assert short_output.shape == (batch, heads, 8, dim)
assert torch.isfinite(short_output).all()
print(actual.shape)
