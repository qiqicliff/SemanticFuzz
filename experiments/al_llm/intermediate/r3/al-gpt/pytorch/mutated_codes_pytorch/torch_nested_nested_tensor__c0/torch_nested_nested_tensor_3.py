import torch
a = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
b = torch.tensor([[5, 6]], dtype=torch.int64)
tensor_list = [a, b]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device=torch.device("cpu"), requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dtype == torch.float64
assert nt.device.type == "cpu"
assert nt.is_leaf and nt.grad_fn is None
assert not nt.requires_grad
parts = nt.unbind()
assert len(parts) == 2
torch.testing.assert_close(nt.values(), torch.cat(tensor_list).to(torch.float64))
print("jagged matrix dtype conversion passed")
