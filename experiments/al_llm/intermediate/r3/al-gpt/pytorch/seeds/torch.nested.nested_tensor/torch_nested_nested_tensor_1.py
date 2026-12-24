import torch
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5])
c = torch.tensor([6, 7, 8, 9])
tensor_list = [a, b, c]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=torch.device("cpu"), requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.is_leaf and nt.grad_fn is None
assert nt.dtype == torch.float32
assert nt.device.type == "cpu"
assert not nt.requires_grad
torch.testing.assert_close(nt.offsets(), torch.tensor([0, 3, 5, 9]))
torch.testing.assert_close(nt.values(), torch.arange(1, 10, dtype=torch.float32))
print("jagged construction passed")
