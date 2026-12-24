import torch

tensor_list = [torch.tensor([1.0, 2.0]), torch.tensor([3.0]), torch.tensor([4.0, 5.0, 6.0])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device="cpu", requires_grad=True, layout=torch.jagged, pin_memory=False)

assert len(tensor_list) == 3
assert nt.dtype == torch.float64
assert nt.dim() == 2
assert nt.is_nested
assert nt.requires_grad is True
assert nt.layout == torch.jagged
assert nt.device.type == "cpu"
assert nt.size(0) == 3

print("requires_grad ok")
