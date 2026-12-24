import torch

tensor_list = [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0]), torch.tensor([6.0, 7.0, 8.0, 9.0])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device="cpu", requires_grad=True, layout=torch.jagged, pin_memory=False)
print("nt:", nt)
print("shape:", nt.shape)
print("dtype:", nt.dtype)
print("requires_grad:", nt.requires_grad)
print("is_leaf:", nt.is_leaf)
print("grad_fn:", nt.grad_fn)
print("layout:", nt.layout)
print("device:", nt.device)
print("is_nested:", nt.is_nested)
print("dim:", nt.dim())
print("size(0):", nt.size(0))
