import torch
import torch.nn as nn
params = [torch.randn(3, 3, requires_grad=True) for _ in range(2)]
for p in params:
    p.grad = torch.randn_like(p) * 2.5
original_grads = [p.grad.clone() for p in params]
torch.nn.utils.clip_grad_value_(params, 1.0, foreach=True)
for p, original in zip(params, original_grads):
    assert p.grad.data_ptr() == original.data_ptr() or p.grad.shape == original.shape
    assert torch.all(p.grad.abs() <= 1.0)
    assert torch.allclose(p.grad, original.clamp(-1.0, 1.0))
assert all(p.grad is not None for p in params)
