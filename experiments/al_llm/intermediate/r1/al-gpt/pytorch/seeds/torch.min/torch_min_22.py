import torch
matrix = torch.tensor([[2.0, -1.0, 4.0], [-1.0, 3.0, 0.0]], requires_grad=True)
result = torch.min(matrix)
assert result.item() == -1.0
assert result.shape == torch.Size([])
result.backward()
expected = torch.tensor([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0]])
assert torch.allclose(matrix.grad, expected)
vector = torch.tensor([7.0, -4.0, 6.0], requires_grad=True)
vector_result = torch.min(vector)
assert vector_result.item() == -4.0
vector_result.backward()
assert torch.equal(vector.grad, torch.tensor([0.0, 1.0, 0.0]))
assert vector_result.ndim == 0
