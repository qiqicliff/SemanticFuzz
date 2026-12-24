import torch
input_data = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
dim = 1
correction = 0
keepdim = True
out = torch.empty((2, 1), dtype=input_data.dtype)
result = torch.var(input_data, dim=dim, correction=correction, keepdim=keepdim, out=out)
sample_count = input_data.shape[dim]
mean = input_data.mean(dim=dim, keepdim=True)
manual_var = ((input_data - mean) ** 2).sum(dim=dim) / (sample_count - correction)
print("input shape:", tuple(input_data.shape))
print("result shape:", tuple(result.shape))
print("result:", result)
expected = torch.tensor([[2.0 / 3.0], [2.0 / 3.0]])
print("expected:", expected)
assert result.shape == expected.shape
assert torch.allclose(result, expected)
assert torch.allclose(result, manual_var)
assert torch.allclose(out, expected)
print("test passed")
