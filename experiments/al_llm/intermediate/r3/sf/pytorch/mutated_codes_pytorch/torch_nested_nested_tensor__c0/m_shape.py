import torch

tensor_list = [torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9]), torch.tensor([], dtype=torch.int64), torch.tensor([6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

assert nt.is_nested
assert nt.dtype == torch.float32
assert nt.device.type == "cpu"
assert not nt.requires_grad
assert nt.layout == torch.jagged
assert len(nt) == 3
assert nt[0].shape == (9,)
assert nt[1].shape == (0,)
assert nt[2].shape == (15,)
