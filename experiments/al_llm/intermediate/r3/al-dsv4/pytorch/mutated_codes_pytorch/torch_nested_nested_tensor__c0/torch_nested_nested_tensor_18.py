import torch
tensor_list = [torch.tensor([1.0, 2.0, 3.0]), torch.tensor([4.0, 5.0])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float64, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)
print(nt)
print(nt.dtype)
print(nt.layout)
print(nt.device)
assert nt.dtype == torch.float64
assert nt.layout == torch.jagged
assert nt.device == torch.device("cpu")
assert nt.requires_grad == False
padded = nt.to_padded_tensor(padding=0.0)
print(padded)
print(padded.shape)
print("ok")
