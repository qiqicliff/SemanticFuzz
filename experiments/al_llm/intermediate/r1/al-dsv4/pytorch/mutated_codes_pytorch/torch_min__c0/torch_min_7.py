import torch

input_tensor = torch.tensor([3.0, 1.0, 4.0, 2.0], requires_grad=True)
values, indices = torch.min(input_tensor, dim=0, keepdim=False)
loss = values.sum()
loss.backward()
print("values:", values)
print("indices:", indices)
print("grad:", input_tensor.grad)
expected_grad = torch.zeros_like(input_tensor)
expected_grad[indices.item()] = 1.0
assert torch.equal(input_tensor.grad, expected_grad)
print("grad shape:", input_tensor.grad.shape)
print("deterministic subgradient ok")
