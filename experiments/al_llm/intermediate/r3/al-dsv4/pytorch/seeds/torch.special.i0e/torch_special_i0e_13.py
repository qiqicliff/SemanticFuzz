import torch
input_tensor = torch.tensor([[0.0, 1.0], [2.0, 3.0]])
out_tensor = torch.empty_like(input_tensor)
result = torch.special.i0e(input_tensor, out=out_tensor)
print(result)
print(out_tensor)
assert result is out_tensor
assert torch.equal(result, out_tensor)
print("out ok")
