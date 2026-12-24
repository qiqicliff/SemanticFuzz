import torch

x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([2.0, 3.0, 4.0])
result = torch.logaddexp(x, y)
print("result:", result)
expected = torch.log(torch.exp(x) + torch.exp(y))
print("matches:", torch.allclose(result, expected))
print("shape:", result.shape)

small_x = torch.tensor([-50.0, -60.0])
small_y = torch.tensor([-50.0, -60.0])
small_result = torch.logaddexp(small_x, small_y)
print("small:", small_result)
manual_small = torch.log(torch.exp(small_x) + torch.exp(small_y))
print("small matches:", torch.allclose(small_result, manual_small))

a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
b = torch.tensor([1.0, 2.0])
broadcast_result = torch.logaddexp(a, b)
print("broadcast:", broadcast_result)
print("broadcast shape:", broadcast_result.shape)
assert result.shape == (3,)
