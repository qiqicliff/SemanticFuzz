import torch

tensor_list = [
    torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    torch.tensor([[5.0, 6.0], [7.0, 8.0]])
]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float32,
    device="cpu",
    requires_grad=False,
    layout=torch.strided,
    pin_memory=False
)
print(nt.is_nested)
print(nt.shape)
