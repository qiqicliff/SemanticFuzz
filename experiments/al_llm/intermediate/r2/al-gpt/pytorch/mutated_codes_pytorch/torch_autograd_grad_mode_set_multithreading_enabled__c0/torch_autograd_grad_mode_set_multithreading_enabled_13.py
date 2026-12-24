import torch

torch.manual_seed(3)
primal = torch.randn(3, requires_grad=True)
tangent = torch.ones_like(primal)

with torch.autograd.forward_ad.dual_level():
    dual = torch.autograd.forward_ad.make_dual(primal, tangent)
    with torch.autograd.grad_mode.set_multithreading_enabled(False):
        value = (dual.square() + 3 * dual).sum()
    primal_value, tangent_value = torch.autograd.forward_ad.unpack_dual(value)

expected_primal = (primal.square() + 3 * primal).sum()
expected_tangent = (2 * primal + 3).sum()
assert torch.allclose(primal_value, expected_primal)
assert torch.allclose(tangent_value, expected_tangent)
assert primal_value.ndim == 0
assert tangent_value.ndim == 0
assert torch.isfinite(primal_value)
assert torch.isfinite(tangent_value)
with torch.autograd.grad_mode.set_multithreading_enabled(True):
    backward = torch.autograd.grad(primal_value, primal)[0]
assert torch.allclose(backward, 2 * primal + 3)
print("forward and backward modes passed")
print(primal)
print(primal_value)
print(tangent_value)
print(backward)
print(expected_tangent)
print(primal.requires_grad)
