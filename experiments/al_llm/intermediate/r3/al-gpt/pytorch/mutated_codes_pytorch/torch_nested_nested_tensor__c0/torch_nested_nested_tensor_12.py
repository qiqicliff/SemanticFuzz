import torch
tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
device = torch.device("cpu")
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=device, requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dtype == torch.float32
assert nt.device == device
assert not nt.requires_grad
assert nt.is_leaf
assert nt.grad_fn is None
parts = nt.unbind()
assert len(parts) == len(tensor_list)
assert all(torch.equal(actual, expected.float()) for actual, expected in zip(parts, tensor_list))
print("jagged construction passed")
