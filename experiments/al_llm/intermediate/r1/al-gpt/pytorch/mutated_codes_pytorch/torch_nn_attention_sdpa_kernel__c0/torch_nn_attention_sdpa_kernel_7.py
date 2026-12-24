import torch
import torch.nn.attention as attention

torch.manual_seed(3)
q = torch.randn(2, 3, 5, 8, requires_grad=True)
k = torch.randn(2, 3, 5, 8, requires_grad=True)
v = torch.randn(2, 3, 5, 8, requires_grad=True)

with attention.sdpa_kernel([attention._SDPBackend.MATH]):
    output = torch.nn.functional.scaled_dot_product_attention(q, k, v)

loss = output.square().mean()
loss.backward()
assert output.shape == q.shape
assert loss.item() > 0
assert q.grad is not None
assert k.grad is not None
assert v.grad is not None
assert torch.isfinite(q.grad).all() and torch.isfinite(k.grad).all()
assert torch.isfinite(v.grad).all()
print(float(loss))
