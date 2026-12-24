import torch

tensor_list = [torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0]])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device=torch.device("cpu"), requires_grad=False, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.layout == torch.strided
assert nt.device.type == "cpu"
assert not nt.requires_grad
assert nt.is_leaf
assert nt.grad_fn is None
padded = nt.to_padded_tensor(-1.0)
expected = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [-1.0, -1.0]]])
assert padded.shape == (2, 2, 2)
assert padded.dtype == torch.float32
torch.testing.assert_close(padded, expected)
