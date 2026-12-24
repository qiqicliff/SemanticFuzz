import torch
param = torch.nn.Parameter(torch.zeros(4))
param.grad = torch.tensor([-0.4, 0.0, 0.3, 0.8])
original = param.grad.clone()
grad_object = param.grad
torch.nn.utils.clip_grad_value_([param], 1.0, foreach=True)
assert param.grad is grad_object
assert torch.equal(param.grad, original)
assert param.grad.min().item() >= -1.0
assert param.grad.max().item() <= 1.0
assert param.grad[0].item() == -0.4
assert param.grad[3].item() == 0.8
print("in-range gradients unchanged")
