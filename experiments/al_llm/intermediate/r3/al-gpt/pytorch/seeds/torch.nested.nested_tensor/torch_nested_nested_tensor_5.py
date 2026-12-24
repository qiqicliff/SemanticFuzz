import torch

source = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
tensor_list = [source * 2, source[:2] + 1]
assert all(t.grad_fn is not None for t in tensor_list)
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device=torch.device("cpu"), requires_grad=True, layout=torch.jagged, pin_memory=False)
assert nt.layout == torch.jagged
assert nt.dtype == torch.float64
assert nt.device.type == "cpu"
assert nt.requires_grad
assert nt.is_leaf
assert nt.grad_fn is None
assert source.grad is None
for actual, expected in zip(nt.unbind(), tensor_list):
    torch.testing.assert_close(actual, expected.detach().to(torch.float64))
