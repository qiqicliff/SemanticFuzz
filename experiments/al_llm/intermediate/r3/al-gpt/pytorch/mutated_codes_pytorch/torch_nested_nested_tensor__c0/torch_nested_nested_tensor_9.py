import torch
device = torch.device("cpu")
tensor_list = [torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0]])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device=device, requires_grad=False, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.strided
assert nt.dtype == torch.float64
assert nt.device == device
assert nt.is_leaf and nt.grad_fn is None
assert not nt.requires_grad
padded = torch.nested.to_padded_tensor(nt, padding=-1.0)
expected = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [-1.0, -1.0]]], dtype=torch.float64)
assert padded.shape == (2, 2, 2)
torch.testing.assert_close(padded, expected)
print("strided padding passed")
