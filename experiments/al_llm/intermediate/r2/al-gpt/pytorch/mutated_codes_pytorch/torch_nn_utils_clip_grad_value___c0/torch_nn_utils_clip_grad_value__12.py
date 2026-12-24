import torch
param = torch.nn.Parameter(torch.zeros(3, 3))
param.grad = torch.tensor([[2.0, -2.0, 0.5], [0.0, 1.5, -0.5], [-3.0, 0.25, 1.0]])
grad_ref = param.grad
result = torch.nn.utils.clip_grad_value_([param], 1.0)
assert result is None
assert param.grad is grad_ref
assert torch.all(param.grad.abs() <= 1.0)
assert param.grad[0, 0].item() == 1.0
assert param.grad[0, 1].item() == -1.0
assert param.grad[1, 0].item() == 0.0
assert param.grad[2, 1].item() == 0.25
assert param.grad[2, 2].item() == 1.0
print("single tensor clipping passed")
