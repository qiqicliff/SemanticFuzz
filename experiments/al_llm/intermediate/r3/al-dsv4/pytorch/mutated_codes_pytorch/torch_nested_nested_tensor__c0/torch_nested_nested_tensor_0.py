import torch

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float32,
    device="cpu",
    requires_grad=False,
    layout=torch.jagged,
    pin_memory=False,
)

assert nt.dtype == torch.float32
assert nt.layout == torch.jagged
assert not nt.requires_grad
assert nt.device.type == "cpu"
print("basic creation ok")
