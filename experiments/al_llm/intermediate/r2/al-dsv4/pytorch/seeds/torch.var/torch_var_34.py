import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
result = torch.var(input_data, dim=0, correction=1, keepdim=False)
expected = torch.tensor([4.5, 4.5, 4.5])
assert torch.allclose(result, expected)
print("dim=0 variance:", result)

data2 = torch.tensor([1.0, 2.0, 3.0, 4.0])
result2 = torch.var(data2, dim=0, correction=1, keepdim=False)
expected2 = torch.tensor(5.0 / 3.0)
assert torch.allclose(result2, expected2)
print("1d variance:", result2)

matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
result3 = torch.var(matrix, dim=1, correction=0, keepdim=True)
print("keepdim shape:", result3.shape)
assert result3.shape == (3, 1)
print("row var (corr=0):", result3)
print("done")
