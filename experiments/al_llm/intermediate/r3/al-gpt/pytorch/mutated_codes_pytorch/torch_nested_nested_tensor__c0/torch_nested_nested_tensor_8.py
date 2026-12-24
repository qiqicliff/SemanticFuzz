import torch
device = torch.device("cpu")
tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=device, requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dtype == torch.float32
assert nt.device == device
assert nt.is_leaf
assert nt.grad_fn is None
assert not nt.requires_grad
assert torch.equal(nt.offsets(), torch.tensor([0, 3, 5, 9]))
assert torch.equal(nt.values(), torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.float32))
assert all(torch.equal(actual, expected.float()) for actual, expected in zip(nt.unbind(), tensor_list))
print("jagged construction passed")
