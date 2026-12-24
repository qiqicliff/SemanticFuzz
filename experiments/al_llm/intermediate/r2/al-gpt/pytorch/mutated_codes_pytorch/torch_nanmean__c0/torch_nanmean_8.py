import torch
input_data = torch.tensor([
    [1.0, float("nan"), 3.0],
    [4.0, 5.0, float("nan")]
])
dim = 1
keepdim = False
dtype = torch.float32
result = torch.nanmean(
    input_data,
    dim=dim,
    keepdim=keepdim,
    dtype=dtype
)
print("input:", input_data)
print("dim:", dim)
print("keepdim:", keepdim)
print("dtype:", dtype)
print("result:", result)
print("shape:", result.shape)
print("nan count:", torch.isnan(result).sum().item())
