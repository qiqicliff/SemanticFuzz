import torch

tensor_list = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]
nt = torch.nested.nested_tensor(tensor_list, dtype=torch.float32, device="cpu", requires_grad=False, layout=torch.jagged, pin_memory=False)

padded = nt.to_padded_tensor(padding=0.0)
assert padded.shape == (2, 3)
assert padded.dtype == torch.float32
assert nt.layout == torch.jagged
assert padded.is_contiguous()
assert padded[0, 2].item() == 3.0
assert padded[1, 2].item() == 0.0
assert nt.device.type == "cpu"

print("padding ok")
