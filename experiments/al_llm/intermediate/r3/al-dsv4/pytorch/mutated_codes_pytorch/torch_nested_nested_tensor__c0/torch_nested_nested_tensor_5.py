import torch
tensor_list = [torch.ones(2, 2), torch.full((2, 2), 2), torch.full((2, 2), 3)]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float64,
    device="cpu",
    requires_grad=True,
    layout=torch.strided,
    pin_memory=False,
)
assert nt.layout == torch.strided
assert nt.dtype == torch.float64
assert nt.requires_grad is True
print(nt)
