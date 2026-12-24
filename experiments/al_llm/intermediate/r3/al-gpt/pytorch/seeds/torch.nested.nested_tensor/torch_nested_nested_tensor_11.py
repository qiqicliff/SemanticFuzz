import torch
device = torch.device("cpu")
tensor_list = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]]), torch.tensor([[7, 8], [9, 10], [11, 12]])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.int64, device=device, requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dtype == torch.int64
assert nt.device == device
assert not nt.requires_grad
assert nt.is_leaf and nt.grad_fn is None
assert torch.equal(nt.offsets(), torch.tensor([0, 2, 3, 6]))
assert nt.values().shape == (6, 2)
assert torch.equal(nt.values(), torch.cat(tensor_list, dim=0))
assert all(torch.equal(actual, expected) for actual, expected in zip(nt.unbind(), tensor_list))
print("jagged matrix construction passed")
