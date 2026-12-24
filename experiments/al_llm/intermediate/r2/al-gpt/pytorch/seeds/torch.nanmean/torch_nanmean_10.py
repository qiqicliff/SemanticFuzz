import torch
input_data = torch.tensor([
    [[1.0, float("nan")], [3.0, 5.0]],
    [[float("nan"), 7.0], [9.0, 11.0]]
])
dim = (1, 2)
keepdim = True
output = torch.empty((2, 1, 1), dtype=torch.float32)
result = torch.nanmean(
    input_data,
    dim=dim,
    keepdim=keepdim,
    dtype=torch.float32,
    out=output
)
print("input:", input_data)
print("dim:", dim)
print("keepdim:", keepdim)
print("output:", output)
print("result is output:", result.data_ptr() == output.data_ptr())
print("shape:", result.shape)
print("values:", result.flatten().tolist())
