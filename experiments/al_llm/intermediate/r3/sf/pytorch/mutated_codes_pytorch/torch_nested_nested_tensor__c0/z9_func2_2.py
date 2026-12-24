import torch

tensor_list = [torch.tensor([1, 2, 3], dtype=torch.float32), torch.tensor([4, 5], dtype=torch.float32), torch.tensor([6, 7, 8, 9], dtype=torch.float32)]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

try:
    with torch.amp.autocast('cpu', dtype=torch.bfloat16):
        nt_softmax = torch.nn.functional.softmax(nt, dim=-1)
except Exception:
    pass
