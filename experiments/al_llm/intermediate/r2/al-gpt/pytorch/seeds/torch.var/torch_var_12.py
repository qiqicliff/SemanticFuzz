import torch
input_data = torch.tensor(
    [[1.0, 2.0, 3.0],
     [4.0, 5.0, 6.0]]
)
result = torch.var(
    input_data,
    dim=0,
    correction=1,
    keepdim=False,
)
print("input shape:", input_data.shape)
print("result:", result)
print("result shape:", result.shape)
print("result dtype:", result.dtype)
print("correction:", 1)
print("keepdim:", False)
print("dim:", 0)
