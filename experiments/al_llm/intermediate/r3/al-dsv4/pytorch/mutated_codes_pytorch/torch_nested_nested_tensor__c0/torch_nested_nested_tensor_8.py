import torch

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5]), torch.tensor([6, 7, 8, 9])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

print("nt:", nt)
print("shape:", nt.shape)
print("dtype:", nt.dtype)
print("device:", nt.device)
print("layout:", nt.layout)
print("requires_grad:", nt.requires_grad)
print("is_leaf:", nt.is_leaf)
print("is_nested:", nt.is_nested)
print("length:", len(nt))
print("dim:", nt.dim())
