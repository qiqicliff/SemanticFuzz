import torch
input_data = torch.tensor([
    [float("nan"), float("nan")],
    [2.0, 6.0],
    [8.0, float("nan")]
])
dim = 0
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
print("first value is nan:", torch.isnan(result[0]).item())
print("second value:", result[1].item())
