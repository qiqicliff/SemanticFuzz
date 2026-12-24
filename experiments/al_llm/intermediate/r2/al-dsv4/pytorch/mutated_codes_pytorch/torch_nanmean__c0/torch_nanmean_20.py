import torch

input_data = torch.tensor([[1.0, float('nan'), 3.0], [4.0, 5.0, float('nan')]])
dim = 1
keepdim = False
dtype = torch.float32
result = torch.nanmean(input_data, dim=dim, keepdim=keepdim, dtype=dtype)
print("input:", input_data)
print("result:", result)
print("shape:", result.shape)
print("dtype:", result.dtype)
print("keepdim:", keepdim)
print("dim:", dim)
print("nan count in input:", torch.isnan(input_data).sum().item())
print("nan count in result:", torch.isnan(result).sum().item())
expected = torch.tensor([2.0, 4.5])
print("expected:", expected)
print("allclose:", torch.allclose(result, expected, equal_nan=True))
print("ndim input:", input_data.ndim)
print("ndim result:", result.ndim)
print("execution successful")
