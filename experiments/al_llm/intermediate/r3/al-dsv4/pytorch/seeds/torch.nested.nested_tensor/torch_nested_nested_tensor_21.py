import torch
tensor_list = [
    torch.tensor([[1, 2, 3], [4, 5, 6]]),
    torch.tensor([[7, 8, 9], [10, 11, 12]]),
]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float32,
    device="cpu",
    requires_grad=True,
    layout=torch.strided,
    pin_memory=False,
)
print(nt)
print(nt.requires_grad)
print(nt.is_leaf)
