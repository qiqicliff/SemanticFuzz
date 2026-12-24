import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
out_tensor = torch.empty(2)
torch.var(input_data, dim=1, correction=1, keepdim=False, out=out_tensor)
expected = torch.tensor([1.0, 1.0])
assert torch.allclose(out_tensor, expected)
print("out var:", out_tensor)

data = torch.tensor([2.0, 4.0, 6.0, 8.0])
result = torch.var(data, dim=0, correction=0, keepdim=True)
print("keepdim result:", result)
assert result.shape == (1,)
assert torch.allclose(result, torch.tensor([5.0]))

data2 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result2 = torch.var(data2, dim=1, correction=2, keepdim=False)
print("correction=2:", result2)
assert torch.allclose(result2, torch.tensor([2.0, 2.0]))

print("OK")
