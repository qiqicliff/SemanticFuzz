import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=1, keepdim=True)
print("shape:", result.shape)
print("keepdim output:", result)
assert result.shape == (1, 3)
assert torch.allclose(result, torch.tensor([[4.5, 4.5, 4.5]]))

data = torch.tensor([1.0, 1.0, 1.0])
result2 = torch.var(data, dim=0, correction=1, keepdim=False)
print("zero variance:", result2)
assert torch.allclose(result2, torch.tensor(0.0))

data3 = torch.tensor([1.0, 3.0])
result3 = torch.var(data3, dim=0, correction=1, keepdim=False)
print("two sample var:", result3)
assert torch.allclose(result3, torch.tensor(2.0))

print("done")
