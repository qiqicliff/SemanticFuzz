import torch
device = torch.device("cpu")
source = torch.arange(6.0, device=device, requires_grad=True)
tensor_list = [source[:2] * 2, source[2:] * 3]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=device, requires_grad=True, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.requires_grad
assert nt.is_leaf
assert nt.grad_fn is None
loss = torch.nested.to_padded_tensor(nt, padding=0.0).sum()
loss.backward()
assert source.grad is None
assert nt.grad is not None
assert all(torch.equal(part, torch.ones_like(part)) for part in nt.grad.unbind())
print("leaf autograd isolation passed")
