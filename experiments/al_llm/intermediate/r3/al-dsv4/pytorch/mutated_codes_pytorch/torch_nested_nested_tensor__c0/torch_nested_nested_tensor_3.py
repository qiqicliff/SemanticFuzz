import torch

tensor_list = [torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=True, layout=torch.strided, pin_memory=False)

assert nt.layout == torch.strided
assert nt.dim() == 3
assert nt.size(0) == 2
assert nt.size(1) == 2
assert nt.size(2) == 2
assert nt.requires_grad is True
assert nt.grad is None

dense = nt.to_dense()
assert dense.shape == (2, 2, 2)
print("strided ok")
