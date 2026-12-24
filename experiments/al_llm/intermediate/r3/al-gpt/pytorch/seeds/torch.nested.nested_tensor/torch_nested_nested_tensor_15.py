import torch
tensor_list = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]]), torch.tensor([[7, 8], [9, 10], [11, 12]])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.int64, device=torch.device("cpu"), requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dtype == torch.int64
assert nt.device.type == "cpu"
assert not nt.requires_grad
assert nt.grad_fn is None
offsets = nt.offsets()
assert torch.equal(offsets, torch.tensor([0, 2, 3, 6], dtype=torch.int64))
values = nt.values()
assert torch.equal(values, torch.cat(tensor_list, dim=0))
assert all(torch.equal(actual, expected) for actual, expected in zip(nt.unbind(), tensor_list))
print("jagged offsets and values passed")
