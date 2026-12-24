import torch
input_tensor = torch.tensor([[1.0, -2.0], [3.0, -4.0]], requires_grad=True)
output_tensor = torch.neg(input_tensor)
loss = output_tensor.sum()
loss.backward()
expected_grad = torch.ones_like(input_tensor)
assert torch.equal(input_tensor.grad, expected_grad)
print("grad:", input_tensor.grad)
print("test passed")
