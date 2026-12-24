import torch

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

try:
    nt_softmax = torch.nn.functional.softmax(nt, dim=-1)
    nt_cumsum = torch.cumsum(nt_softmax, dim=-1)
except Exception:
    pass
