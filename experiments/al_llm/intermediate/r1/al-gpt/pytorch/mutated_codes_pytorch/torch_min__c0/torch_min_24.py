import torch

input_tensor = torch.tensor([1.0, 1.0, 3.0], requires_grad=True)
result = torch.min(input_tensor)
assert result.item() == 1.0
result.backward()
expected_grad = torch.tensor([0.5, 0.5, 0.0])
assert torch.allclose(input_tensor.grad, expected_grad)

matrix = torch.tensor([[2.0, 1.0], [1.0, 4.0]], requires_grad=True)
global_min = torch.min(matrix)
global_min.backward()
assert global_min.item() == 1.0
assert torch.allclose(matrix.grad, torch.tensor([[0.0, 0.5], [0.5, 0.0]]))
print("torch.min test passed")
