import torch
input_tensor = torch.tensor([2.0, 1.0, 1.0, 3.0], requires_grad=True)
result = torch.min(input_tensor)
assert result.item() == 1.0
result.backward()
expected_grad = torch.tensor([0.0, 0.5, 0.5, 0.0])
assert torch.equal(input_tensor.grad, expected_grad)
assert input_tensor.grad.sum().item() == 1.0
assert (input_tensor.grad >= 0).all()
assert input_tensor.grad[0].item() == 0.0
assert input_tensor.grad[3].item() == 0.0
assert torch.min(torch.tensor([4.0, 6.0])).item() == 4.0
assert torch.min(torch.tensor([-3.0, -3.0])).item() == -3.0
