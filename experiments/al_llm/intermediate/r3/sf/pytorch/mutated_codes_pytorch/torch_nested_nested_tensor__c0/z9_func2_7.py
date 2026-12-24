import torch
import torch.fx

def nested_relu(x):
    return torch.relu(x)

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

try:
    traced = torch.fx.symbolic_trace(nested_relu)
    out = traced(nt)
except Exception:
    pass
