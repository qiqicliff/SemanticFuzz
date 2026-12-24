import torch

x = torch.tensor([[1.0, 4.0], [3.0, 2.0]], requires_grad=True)
result = torch.min(x, dim=0, keepdim=False)
loss = result.values.sum()
loss.backward()
print("gradient:", x.grad)
expected = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
assert torch.equal(x.grad, expected)
assert result.values.shape == (2,)
assert result.indices.shape == (2,)
print("values:", result.values)
print("indices:", result.indices)
print("ok")
