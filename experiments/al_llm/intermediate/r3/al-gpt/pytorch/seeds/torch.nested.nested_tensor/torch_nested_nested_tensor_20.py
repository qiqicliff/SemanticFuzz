import torch
device = torch.device("cpu")
dtype = torch.float32
tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=dtype, device=device, requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.device == device
assert nt.dtype == dtype
assert nt.layout == torch.jagged
assert nt.is_leaf
assert not nt.requires_grad
parts = nt.unbind()
assert len(parts) == len(tensor_list)
for actual, expected in zip(parts, tensor_list):
    torch.testing.assert_close(actual, expected.to(dtype=dtype))
assert sum(part.numel() for part in parts) == 9
