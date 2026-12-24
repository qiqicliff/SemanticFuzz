import torch
tensor_list = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]])]
device = torch.device("cpu")
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device=device, requires_grad=False, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.strided
assert nt.dtype == torch.float64
assert nt.device == device
assert nt.is_leaf
assert nt.grad_fn is None
padded = torch.nested.to_padded_tensor(nt, 0.0)
expected = torch.tensor([[[1, 2], [3, 4]], [[5, 6], [0, 0]]], dtype=torch.float64)
assert padded.shape == (2, 2, 2)
assert torch.equal(padded, expected)
print("strided padding passed")
