import torch

x = torch.randn(3, 3, requires_grad=True)
y = x ** 2
z = y.sum()

torch.autograd.grad_mode.set_multithreading_enabled(float('inf'))
z.backward()
grad1 = x.grad.clone()

torch.autograd.grad_mode.set_multithreading_enabled(float('-inf'))
x.grad.zero_()
z.backward()
grad2 = x.grad.clone()

assert grad1.shape == grad2.shape
assert grad1.dtype == grad2.dtype
assert torch.allclose(grad1, grad2, atol=1e-6)
