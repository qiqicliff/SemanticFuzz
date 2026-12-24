import torch
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6, 7]])
c = torch.tensor([[8, 9]])
tensor_list = [a, b, c]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float32,
    device="cpu",
    requires_grad=False,
    layout=torch.jagged,
    pin_memory=False,
)
assert nt.is_nested
assert nt.layout == torch.jagged
assert nt.dim() == 3
assert nt.size(0) == 3
print(nt)
