import torch
tensor_list = [torch.tensor([1, 2]), torch.tensor([3]), torch.tensor([4, 5, 6])]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float32,
    device="cpu",
    requires_grad=True,
    layout=torch.jagged,
    pin_memory=False,
)
padded = nt.to_padded_tensor(padding=0.0)
assert padded.shape == (3, 3)
assert padded[0, 2] == 0.0
assert nt.requires_grad is True
print(padded)
