import torch

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

try:
    nt_half = nt.to(torch.half)
    nt2 = torch.nested.nested_tensor([t.half() for t in tensor_list], dtype=torch.half, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)
except Exception:
    pass
