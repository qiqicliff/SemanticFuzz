import torch
input_tensor = torch.tensor([[1.0, 5.0], [4.0, 2.0]], requires_grad=True)
result = torch.min(input_tensor, dim=0, keepdim=False)
loss = result.values.sum()
loss.backward()
min_grad = input_tensor.grad.clone()
expected_grad = torch.zeros_like(input_tensor)
expected_grad[0, 0] = 1.0
expected_grad[1, 1] = 1.0
assert torch.equal(min_grad, expected_grad)
print("values:", result.values)
print("indices:", result.indices)
print("gradient:", input_tensor.grad)
print("gradient ok")
