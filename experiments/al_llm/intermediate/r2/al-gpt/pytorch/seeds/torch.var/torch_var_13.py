import torch
input_data = torch.tensor(
    [[[1.0, 2.0], [3.0, 4.0]],
     [[5.0, 6.0], [7.0, 8.0]]]
)
result = torch.var(
    input_data,
    dim=[0, 2],
    correction=0,
    keepdim=True,
)
print("input shape:", input_data.shape)
print("result:", result)
print("result shape:", result.shape)
print("result ndim:", result.ndim)
print("correction:", 0)
print("keepdim:", True)
print("dim:", [0, 2])
