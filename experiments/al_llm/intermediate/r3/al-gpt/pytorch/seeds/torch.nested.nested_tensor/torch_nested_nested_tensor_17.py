import torch
device = torch.device("cpu")
data = [torch.tensor([1.0, 2.0], requires_grad=True), torch.tensor([3.0], requires_grad=True)]
nt = torch.nested.nested_tensor(data, dtype=torch.float64, device=device, requires_grad=True, layout=torch.jagged, pin_memory=False)
assert nt.is_nested
assert nt.is_leaf
assert nt.grad_fn is None
assert nt.requires_grad
assert nt.dtype == torch.float64
assert nt.layout == torch.jagged
loss = nt.values().square().sum()
loss.backward()
assert nt.grad is not None
assert all(source.grad is None for source in data)
print("jagged leaf autograd passed")
