import torch
import torch.nn.attention as attention

torch.manual_seed(2)
q = torch.randn(2, 2, 4, 8)
k = torch.randn(2, 2, 6, 8)
v = torch.randn(2, 2, 6, 8)
mask = torch.ones(4, 6, dtype=torch.bool)
mask[:, -1] = False

with attention.sdpa_kernel([attention._SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

scores = q @ k.transpose(-2, -1) / (q.size(-1) ** 0.5)
scores = scores.masked_fill(~mask, float("-inf"))
expected = torch.softmax(scores, dim=-1) @ v
assert output.shape == (2, 2, 4, 8)
assert torch.isfinite(output).all()
assert torch.allclose(output, expected, atol=1e-6, rtol=1e-5)
assert torch.allclose(mask[:, -1], torch.zeros(4, dtype=torch.bool))
assert output.dtype == q.dtype
print(output.shape)
