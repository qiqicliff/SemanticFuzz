import torch
device = torch.device("cpu")
data = [torch.arange(6, dtype=torch.float32).reshape(3, 2), torch.ones(1, 2)]
nt = torch.nested.nested_tensor(data, dtype=torch.float64, device=device, requires_grad=False, layout=torch.strided, pin_memory=False)
assert nt.is_nested
assert nt.is_leaf
assert nt.grad_fn is None
assert nt.device == device
assert nt.dtype == torch.float64
assert nt.layout == torch.strided
parts = nt.unbind()
assert [tuple(part.shape) for part in parts] == [(3, 2), (1, 2)]
assert all(torch.equal(part, source.double()) for part, source in zip(parts, data))
assert not nt.requires_grad
print("strided matrix construction passed")
