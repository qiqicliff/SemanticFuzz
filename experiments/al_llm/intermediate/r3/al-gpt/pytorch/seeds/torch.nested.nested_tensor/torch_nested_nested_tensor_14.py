import torch
source = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
derived = source * 2.0
tensor_list = [derived, torch.tensor([4.0, 5.0])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=torch.device("cpu"), requires_grad=True, layout=torch.strided, pin_memory=False)
assert nt.is_leaf
assert nt.grad_fn is None
assert nt.requires_grad
loss = torch.nested.to_padded_tensor(nt, 0.0).sum()
loss.backward()
assert source.grad is None
assert nt.grad is not None
gradient_parts = nt.grad.unbind()
assert all(torch.equal(part, torch.ones_like(part)) for part in gradient_parts)
print("leaf autograd isolation passed")
