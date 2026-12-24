import torch

tensor_list = [torch.arange(n) for n in (3, 5, 2)]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)
print("nt:", nt)
print("shape:", nt.shape)
print("dtype:", nt.dtype)
print("device:", nt.device)
print("layout:", nt.layout)
print("requires_grad:", nt.requires_grad)
print("is_nested:", nt.is_nested)
print("dim:", nt.dim())
print("size(0):", nt.size(0))
print("is_leaf:", nt.is_leaf)
print("len:", len(nt))
