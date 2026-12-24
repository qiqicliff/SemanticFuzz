import torch

tensor_list = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
nt = torch.nested.nested_tensor(
    tensor_list,
    dtype=torch.float32,
    device="cpu",
    requires_grad=True,
    layout=torch.jagged,
    pin_memory=False
)
loss = nt.sum()
loss.backward()
print(loss.item())
print(nt.grad)
