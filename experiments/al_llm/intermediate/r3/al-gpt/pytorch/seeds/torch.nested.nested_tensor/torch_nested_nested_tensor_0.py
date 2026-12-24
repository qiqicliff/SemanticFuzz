import torch
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5])
c = torch.tensor([6, 7, 8, 9])
tensor_list = [a, b, c]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=torch.device("cpu"), requires_grad=False, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.is_leaf
assert nt.grad_fn is None
assert nt.dtype == torch.float32
assert nt.device.type == "cpu"
assert not nt.requires_grad
expected = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0], [6, 7, 8, 9]], dtype=torch.float32)
torch.testing.assert_close(nt.to_padded_tensor(0), expected)
print("strided construction passed")
