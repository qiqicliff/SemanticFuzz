import torch

tensor_list = [torch.tensor([1, 2, 3], dtype=torch.float32, requires_grad=True), torch.tensor([4, 5], dtype=torch.float32, requires_grad=True), torch.tensor([6, 7, 8, 9], dtype=torch.float32, requires_grad=True)]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=True, layout=torch.jagged, pin_memory=False)

try:
    nt_relu = torch.relu(nt)
except Exception:
    pass

try:
    loss = nt_relu.sum()
    loss.backward()
except Exception:
    pass
