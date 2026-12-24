import torch

tensor_list = [torch.arange(3), torch.arange(2)]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float64,
    device="cpu",
    requires_grad=False,
    layout=torch.jagged,
    pin_memory=False
)
print(nt.dtype)
print(nt.device)
print(nt.layout)
