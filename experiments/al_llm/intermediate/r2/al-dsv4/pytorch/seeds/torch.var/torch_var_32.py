import torch
input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
correction = 2
keepdim = False
result = torch.var(input_data, correction=correction, keepdim=keepdim)
sample_count = input_data.numel()
mean = input_data.mean()
manual_var = ((input_data - mean) ** 2).sum() / (sample_count - correction)
print("input data:")
print(input_data)
print("sample count:", sample_count)
print("mean:", mean.item())
print("result:", result.item())
print("manual var:", manual_var.item())
expected = torch.tensor(4.375)
print("expected:", expected.item())
assert result.shape == expected.shape
assert torch.allclose(result, expected)
assert torch.allclose(result, manual_var)
print("test passed")
