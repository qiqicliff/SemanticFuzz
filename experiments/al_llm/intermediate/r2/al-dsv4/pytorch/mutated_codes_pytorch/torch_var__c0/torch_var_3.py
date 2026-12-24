import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

result = torch.var(input_data, dim=1, correction=0, keepdim=True)

print("result:", result)

print("shape:", result.shape)

expected = torch.tensor([[2.0 / 3.0], [2.0 / 3.0]])
print("matches:", torch.allclose(result, expected))

mean = input_data.mean(dim=1, keepdim=True)
print("mean:", mean)

manual = ((input_data - mean) ** 2).mean(dim=1, keepdim=True)
print("manual:", manual)

assert torch.allclose(result, manual)
