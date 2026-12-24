import torch
device = torch.device("cpu")
data = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(data, dtype=torch.float32, device=device, requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.is_leaf
assert nt.grad_fn is None
assert not nt.requires_grad
assert nt.device == device
assert nt.dtype == torch.float32
assert nt.layout == torch.jagged
parts = nt.unbind()
assert len(parts) == len(data)
assert all(torch.equal(actual, expected.float()) for actual, expected in zip(parts, data))
print("jagged CPU construction passed")
