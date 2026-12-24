import torch

tensor_list = [torch.tensor([[1, 2], [3, 4]]), torch.tensor([[5, 6]]), torch.tensor([[7, 8], [9, 10], [11, 12]])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.int64, device=torch.device("cpu"), requires_grad=False, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dtype == torch.int64
assert nt.device.type == "cpu"
assert nt.is_leaf
assert nt.grad_fn is None
assert not nt.requires_grad
parts = nt.unbind()
assert len(parts) == 3
for actual, expected in zip(parts, tensor_list):
    torch.testing.assert_close(actual, expected)
