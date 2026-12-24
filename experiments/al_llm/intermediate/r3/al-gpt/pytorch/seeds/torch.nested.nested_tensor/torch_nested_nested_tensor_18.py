import torch
device = torch.device("cpu")
data = [torch.tensor([1, 2, 3]), torch.tensor([4]), torch.tensor([5, 6])]
nt = torch.nested.nested_tensor(data, dtype=torch.int64, device=device, requires_grad=False, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.is_leaf
assert nt.grad_fn is None
assert not nt.requires_grad
assert nt.device == device
assert nt.dtype == torch.int64
assert nt.layout == torch.strided
padded = torch.nested.to_padded_tensor(nt, padding=-1)
expected = torch.tensor([[1, 2, 3], [4, -1, -1], [5, 6, -1]])
assert torch.equal(padded, expected)
print("strided integer padding passed")
