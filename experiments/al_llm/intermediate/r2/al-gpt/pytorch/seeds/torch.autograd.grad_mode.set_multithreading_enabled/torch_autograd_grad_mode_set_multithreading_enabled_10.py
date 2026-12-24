import torch

torch.manual_seed(3)
base = torch.randn(3, 3, requires_grad=True)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    first_loss = (base.sin() * base).sum()
    first_grad = torch.autograd.grad(first_loss, base, retain_graph=True)[0]
with torch.autograd.grad_mode.set_multithreading_enabled(False):
    second_loss = (base.sin() * base).sum()
    second_grad = torch.autograd.grad(second_loss, base, retain_graph=True)[0]
assert torch.allclose(first_grad, second_grad)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    detached = base.detach().requires_grad_()
    chain = (detached.exp().log()).sum()
    chain_grad = torch.autograd.grad(chain, detached)[0]
assert torch.allclose(chain_grad, torch.ones_like(detached))
for mode in (True, False, True, False):
    with torch.autograd.grad_mode.set_multithreading_enabled(mode):
        sample = torch.randn(2, 2, requires_grad=True)
        output = (sample @ sample).sum()
        gradient = torch.autograd.grad(output, sample)[0]
        assert gradient.shape == sample.shape
print("repeated multithreading toggle test passed")
