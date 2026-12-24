import torch
input_data = torch.tensor(
    [[2.0, 4.0, 6.0],
     [8.0, 10.0, 12.0]],
    dtype=torch.float64,
)
output = torch.empty(3, dtype=torch.float64)
result = torch.var(
    input_data,
    dim=0,
    correction=1,
    keepdim=False,
    out=output,
)
print("result is output:", result.data_ptr() == output.data_ptr())
print("output:", output)
print("shape:", output.shape)
print("dtype:", output.dtype)
print("dim:", 0)
print("correction:", 1)
print("keepdim:", False)
