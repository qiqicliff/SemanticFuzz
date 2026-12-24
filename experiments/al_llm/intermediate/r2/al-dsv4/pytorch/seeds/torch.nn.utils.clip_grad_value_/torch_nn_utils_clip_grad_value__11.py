import torch

p = torch.randn(4, requires_grad=True)
p.grad = torch.randn(4) * 2.0


torch.nn.utils.clip_grad_value_(p, 0.0)


assert torch.all(p.grad == 0)


print(p.grad)
