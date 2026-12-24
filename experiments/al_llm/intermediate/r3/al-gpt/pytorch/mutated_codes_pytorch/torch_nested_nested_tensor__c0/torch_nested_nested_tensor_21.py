import torch
device = torch.device("cpu")
tensor_list = [torch.tensor([1.0, 2.0], requires_grad=True), torch.tensor([3.0], requires_grad=True)]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device=device, requires_grad=True, layout=torch.strided, pin_memory=False)
assert nt.device == device
assert nt.dtype == torch.float64
assert nt.layout == torch.strided
assert nt.is_leaf and nt.requires_grad
assert nt.grad_fn is None
padded = torch.nested.to_padded_tensor(nt, padding=0.0)
torch.testing.assert_close(padded, torch.tensor([[1.0, 2.0], [3.0, 0.0]], dtype=torch.float64))
loss = padded.sum()
loss.backward()
assert nt.grad is not None
assert all(source.grad is None for source in tensor_list)
