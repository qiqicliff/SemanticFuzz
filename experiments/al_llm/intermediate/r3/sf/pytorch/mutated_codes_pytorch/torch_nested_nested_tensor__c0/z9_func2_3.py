import torch

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]

try:
    flat_tensor = torch.cat([t.float() for t in tensor_list], dim=0)
    nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)
except Exception:
    pass
