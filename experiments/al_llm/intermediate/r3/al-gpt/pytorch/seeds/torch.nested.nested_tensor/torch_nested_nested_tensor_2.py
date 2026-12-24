import torch
source = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
derived = source * 2
tensor_list = [derived, derived[:2]]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=torch.device("cpu"), requires_grad=True, layout=torch.strided, pin_memory=False)
assert nt.is_leaf
assert nt.grad_fn is None
assert nt.requires_grad
loss = nt.to_padded_tensor(0).sum()
loss.backward()
assert source.grad is None
assert nt.grad is not None
torch.testing.assert_close(nt.grad.unbind()[0], torch.ones(3))
torch.testing.assert_close(nt.grad.unbind()[1], torch.ones(2))
print("leaf autograd isolation passed")
