import torch

input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

output = torch.empty(2)
result = torch.var(input_data, dim=1, correction=1, keepdim=False, out=output)

print("result:", result)
print("output:", output)
print("shape:", result.shape)

expected = torch.tensor([1.0, 1.0])
print("matches:", torch.allclose(result, expected))

mean = input_data.mean(dim=1, keepdim=True)
manual = ((input_data - mean) ** 2).sum(dim=1) / (input_data.size(1) - 1)
print("manual:", manual)

assert torch.allclose(result, manual)
print("done")
