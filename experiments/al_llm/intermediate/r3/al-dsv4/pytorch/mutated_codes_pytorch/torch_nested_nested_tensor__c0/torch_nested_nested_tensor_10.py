import torch

tensor_list = [torch.tensor([1, 2]), torch.tensor([3, 4, 5]), torch.tensor([6])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=True)
print("nt:", nt)
print("shape:", nt.shape)
print("dtype:", nt.dtype)
print("layout:", nt.layout)
print("device:", nt.device)
print("pin_memory:", nt.is_pinned())
print("is_nested:", nt.is_nested)
print("requires_grad:", nt.requires_grad)
print("is_leaf:", nt.is_leaf)
print("dim:", nt.dim())
print("size(0):", nt.size(0))
