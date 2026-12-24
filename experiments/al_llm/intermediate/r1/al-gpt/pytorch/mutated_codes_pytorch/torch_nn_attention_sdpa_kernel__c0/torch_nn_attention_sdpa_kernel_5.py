import torch
import torch.nn.attention as attention

torch.manual_seed(1)
q = torch.randn(2, 3, 5, 8)
k = torch.randn(2, 3, 5, 8)
v = torch.randn(2, 3, 5, 8)
mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)

with attention.sdpa_kernel([attention._SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

scores = q @ k.transpose(-2, -1) / (q.size(-1) ** 0.5)
scores = scores.masked_fill(mask, float("-inf"))
expected = torch.softmax(scores, dim=-1) @ v
assert output.shape == q.shape
assert torch.isfinite(output).all()
assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)
assert torch.allclose(output[..., 0, :], v[..., 0, :], atol=1e-6)
assert not output.requires_grad
print(output.shape)
