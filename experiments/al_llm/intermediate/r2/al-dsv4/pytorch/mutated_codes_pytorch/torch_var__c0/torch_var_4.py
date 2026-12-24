import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

result = torch.var(input_data, dim=0, correction=0, keepdim=True)

print("result:", result)

print("shape:", result.shape)

expected = torch.tensor([[2.25, 2.25, 2.25]])
print("matches:", torch.allclose(result, expected))

mean = input_data.mean(dim=0, keepdim=True)
print("mean:", mean)

manual = ((input_data - mean) ** 2).sum(dim=0, keepdim=True) / input_data.size(0)
print("manual:", manual)

assert torch.allclose(result, manual)
