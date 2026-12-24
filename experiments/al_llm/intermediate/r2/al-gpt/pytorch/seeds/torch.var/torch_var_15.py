import torch
input_data = torch.tensor(
    [[1.0, 3.0, 5.0],
     [7.0, 9.0, 11.0]],
    requires_grad=True,
)
result = torch.var(
    input_data,
    dim=None,
    correction=0,
    keepdim=True,
)
loss = result.sum()
loss.backward()
print("input shape:", input_data.shape)
print("result:", result)
print("result shape:", result.shape)
print("gradient shape:", input_data.grad.shape)
print("gradient:", input_data.grad)
print("correction:", 0)
print("keepdim:", True)
